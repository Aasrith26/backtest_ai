# portfolio_enhancer/ttm_forecaster/ttm_model.py - FIXED VERSION
"""
TTM Financial Model - Complete implementation
FIXED: Proper initialization + Clear TTM errors
"""

import torch
import torch.nn as nn
from typing import Tuple


class TTMFinancialModel(nn.Module):
    """
    Financial Forecasting Model with TTM backbone
    Requires TTM to be installed - no fallback
    """

    def __init__(self, config, pretrained_path=None):
        super().__init__()
        self.config = config

        # Load pretrained TTM (required!)
        if config.use_pretrained_ttm:
            try:
                from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

                print(f"Loading pretrained TTM from: {config.ttm_model_path}")
                self.ttm_backbone = TinyTimeMixerForPrediction.from_pretrained(
                    config.ttm_model_path
                )
                print("✓ Loaded pretrained TTM successfully!")

                if config.freeze_backbone:
                    for param in self.ttm_backbone.parameters():
                        param.requires_grad = False
                    print("✓ TTM backbone frozen (fine-tuning mode)")

            except ImportError as e:
                print("\n" + "=" * 70)
                print("❌ ERROR: TTM library not found!")
                print("=" * 70)
                print("\nTTM is required when use_pretrained_ttm=True")
                print("\nInstall with:")
                print("  pip install git+https://github.com/ibm-granite/granite-tsfm.git")
                print("\nOr set use_pretrained_ttm=False in config.py to use optimized LSTM")
                print("=" * 70 + "\n")
                raise ImportError(
                    "TTM library (tsfm_public) not found. "
                    "Install with: pip install git+https://github.com/ibm-granite/granite-tsfm.git"
                ) from e

            except Exception as e:
                print("\n" + "=" * 70)
                print("❌ ERROR: Could not load TTM model!")
                print("=" * 70)
                print(f"\nError: {e}")
                print("\nPossible fixes:")
                print("  1. Check internet connection")
                print("  2. Verify model path: ibm-granite/granite-timeseries-ttm-r2")
                print("  3. Check HuggingFace cache: ~/.cache/huggingface/")
                print("  4. Or set use_pretrained_ttm=False in config.py")
                print("=" * 70 + "\n")
                raise RuntimeError(f"Failed to load TTM model: {e}") from e
        else:
            # Use optimized LSTM when TTM disabled
            print("⚠️  use_pretrained_ttm=False: Using optimized LSTM")
            self.ttm_backbone = OptimizedLSTMBackbone(config)

        # Financial Prediction Head (works with both backends)
        self.financial_head = FinancialPredictionHead(
            input_dim=config.hidden_dim,
            hidden_dims=config.financial_head_hidden_dims,
            dropout=config.financial_head_dropout,
            n_assets=config.n_assets,
            n_outputs=config.n_outputs
        )

        # Regime classifier
        self.regime_classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_regimes)
        )

    def forward(self, context, exogenous=None):
        """
        Forward pass

        Args:
            context: [batch, seq_len, n_assets] - Historical returns
            exogenous: [batch, seq_len, n_exog] - Exogenous features

        Returns:
            predictions: [batch, n_assets, n_outputs]
            regime_logits: [batch, n_regimes]
        """
        # Combine context and exogenous
        if exogenous is not None:
            x = torch.cat([context, exogenous], dim=-1)
        else:
            x = context

        # Extract features using backbone
        if isinstance(self.ttm_backbone, OptimizedLSTMBackbone):
            features = self.ttm_backbone(x)
        else:
            # TTM backbone
            outputs = self.ttm_backbone(x)
            if isinstance(outputs, tuple):
                features = outputs[0].mean(dim=1)
            else:
                features = outputs.mean(dim=1)

        # Generate predictions
        predictions = self.financial_head(features)
        regime_logits = self.regime_classifier(features)

        return predictions, regime_logits


class OptimizedLSTMBackbone(nn.Module):
    """
    Optimized LSTM Backbone
    Improved from original placeholder with:
    - LayerNorm for stability
    - Residual connections
    - Better initialization
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        input_size = config.n_channels + config.n_exog

        # Input projection
        self.input_proj = nn.Linear(input_size, config.hidden_dim)
        self.input_norm = nn.LayerNorm(config.hidden_dim)

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
        )

        # Output projection with residual
        self.output_proj = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim)
        )

        self.output_norm = nn.LayerNorm(config.hidden_dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Improved weight initialization - FIXED"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    # LSTM weights
                    nn.init.orthogonal_(param)
                else:
                    # Linear layer weights (2D tensors)
                    if param.dim() >= 2:
                        nn.init.xavier_uniform_(param)
                    else:
                        # 1D tensors (shouldn't happen for weights)
                        nn.init.normal_(param, mean=0.0, std=0.01)
            elif 'bias' in name:
                # Always initialize biases to zero
                nn.init.zeros_(param)

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, features]
        Returns:
            features: [batch, hidden_dim]
        """
        batch_size = x.shape[0]

        # Input projection + normalization
        x = self.input_proj(x)
        x = self.input_norm(x)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state
        features = h_n[-1]  # [batch, hidden_dim]

        # Output projection with residual
        projected = self.output_proj(features)
        features = self.output_norm(features + projected)  # Residual connection

        return features


class FinancialPredictionHead(nn.Module):
    """
    Multi-task prediction head for financial forecasting
    Outputs: mean, p10, p50, p90, sharpe for each asset
    """

    def __init__(self, input_dim, hidden_dims, dropout, n_assets, n_outputs):
        super().__init__()

        self.n_assets = n_assets
        self.n_outputs = n_outputs

        # Build deeper MLP
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),  # Added LayerNorm
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)

        # Final projection
        self.output_proj = nn.Linear(prev_dim, n_assets * n_outputs)

        # Initialize
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, features):
        """
        Args:
            features: [batch, input_dim]
        Returns:
            predictions: [batch, n_assets, n_outputs]
        """
        x = self.mlp(features)
        x = self.output_proj(x)

        # Reshape
        batch_size = x.shape[0]
        predictions = x.view(batch_size, self.n_assets, self.n_outputs)

        return predictions


def create_ttm_model(config):
    """
    Create TTM model
    Will use pretrained TTM if use_pretrained_ttm=True, otherwise optimized LSTM
    """
    model = TTMFinancialModel(config)
    model = model.to(config.device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    backbone_type = "TTM-R2 (pretrained)" if config.use_pretrained_ttm else "Optimized LSTM"

    print(f"✓ TTM Model initialized on {config.device}")
    print(f"  Backbone: {backbone_type}")
    print(f"  Financial Head: {config.n_assets} assets, {config.n_outputs} outputs")
    print(f"\n{'=' * 60}")
    print(f"Model Summary:")
    print(f"{'=' * 60}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Device: {config.device}")
    print(f"{'=' * 60}\n")

    return model
