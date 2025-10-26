# portfolio_enhancer/ttm_forecaster/ttm_model.py - FINAL STABLE VERSION
"""
TTM Financial Model - Complete implementation
FIXED:
- Proper initialization
- Context length override for pre-trained TTM
- Clearer model summary
- Compatible with both TTM and custom LSTM
"""

import torch
import torch.nn as nn
from typing import Tuple


class TTMFinancialModel(nn.Module):
    """
    Financial Forecasting Model with TTM backbone
    """

    def __init__(self, config, pretrained_path=None):
        super().__init__()
        self.config = config

        # Load pretrained TTM or fallback
        if config.use_pretrained_ttm:
            try:
                from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

                print(f"Loading pretrained TTM from: {config.ttm_model_path}")
                self.ttm_backbone = TinyTimeMixerForPrediction.from_pretrained(
                    config.ttm_model_path,
                    revision=getattr(config, "ttm_revision", "main"),
                    context_length=config.context_length,
                    num_input_channels=config.n_channels + config.n_exog,  # 10 channels
                    patch_length=16,  # Critical: patch size
                    num_patches=16,  # context_length / patch_length = 256/16
                )

                print("✓ Loaded pretrained TTM successfully!")
                print(f"  ✓ Backbone context length: {self.ttm_backbone.config.context_length}")

                # Optionally freeze backbone
                if config.freeze_backbone:
                    for param in self.ttm_backbone.parameters():
                        param.requires_grad = False
                    print("✓ TTM backbone frozen for fine-tuning")

            except ImportError as e:
                print("\n" + "=" * 70)
                print("❌ ERROR: TTM library not found!")
                print("=" * 70)
                print("TTM is required when use_pretrained_ttm=True")
                print("Install TTM with:\n  pip install git+https://github.com/ibm-granite/granite-tsfm.git")
                print("\nOr set use_pretrained_ttm=False in config.py to fallback to Optimized LSTM.")
                print("=" * 70)
                raise e
            except Exception as e:
                print("\n" + "=" * 70)
                print("❌ ERROR: Could not load TTM model!")
                print("=" * 70)
                print(f"Error: {e}\n")
                print("Possible fixes:")
                print("  - Verify model path: ibm-granite/granite-timeseries-ttm-r2")
                print("  - Check HuggingFace cache in ~/.cache/huggingface/")
                print("  - Or set use_pretrained_ttm=False in config.py")
                print("=" * 70)
                raise RuntimeError(f"Failed to load TTM model: {e}")

        else:
            print("⚠️ use_pretrained_ttm=False: Using optimized LSTM implementation")
            self.ttm_backbone = OptimizedLSTMBackbone(config)

        # Financial Prediction Head
        self.financial_head = FinancialPredictionHead(
            input_dim=config.hidden_dim,
            hidden_dims=config.financial_head_hidden_dims,
            dropout=config.financial_head_dropout,
            n_assets=config.n_assets,
            n_outputs=config.n_outputs,
        )

        # Regime classifier
        self.regime_classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_regimes),
        )

    def forward(self, context, exogenous=None):
        """
        Forward pass for financial forecasting.
        context: [batch, seq_len, n_assets]
        exogenous: [batch, seq_len, n_exog]
        """
        # Combine inputs
        x = torch.cat([context, exogenous], dim=-1) if exogenous is not None else context

        # Extract features
        if isinstance(self.ttm_backbone, OptimizedLSTMBackbone):
            features = self.ttm_backbone(x)
        else:
            outputs = self.ttm_backbone(x)
            if isinstance(outputs, tuple):  # (preds, hidden)
                features = outputs[0].mean(dim=1)
            else:
                features = outputs.mean(dim=1)

        # Multi-task heads
        predictions = self.financial_head(features)
        regime_logits = self.regime_classifier(features)
        return predictions, regime_logits


# =====================================================================
# BACKUP BACKBONE (WHEN TTM DISABLED)
# =====================================================================
class OptimizedLSTMBackbone(nn.Module):
    """
    Optimized LSTM Backbone used when TTM is not available.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        input_size = config.n_channels + config.n_exog

        # Input projection & normalization
        self.input_proj = nn.Linear(input_size, config.hidden_dim)
        self.input_norm = nn.LayerNorm(config.hidden_dim)

        # LSTM Encoder
        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self._init_weights()

    def _init_weights(self):
        """Improved LSTM initialization method."""
        for name, param in self.named_parameters():
            if "weight" in name:
                if "lstm" in name:
                    nn.init.orthogonal_(param)
                elif param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.normal_(param, mean=0.0, std=0.01)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x):
        """Return contextual features."""
        x = self.input_proj(x)
        x = self.input_norm(x)
        lstm_out, (h_n, _) = self.lstm(x)
        features = h_n[-1]  # last hidden state
        projected = self.output_proj(features)
        return self.output_norm(features + projected)  # residual


# =====================================================================
# FINANCIAL HEAD
# =====================================================================
class FinancialPredictionHead(nn.Module):
    """
    Multi-task prediction head for mean / quantiles / Sharpe.
    """

    def __init__(self, input_dim, hidden_dims, dropout, n_assets, n_outputs):
        super().__init__()
        self.n_assets = n_assets
        self.n_outputs = n_outputs

        layers = []
        prev_dim = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden

        self.mlp = nn.Sequential(*layers)
        self.output_proj = nn.Linear(prev_dim, n_assets * n_outputs)

        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, features):
        x = self.mlp(features)
        x = self.output_proj(x)
        batch_size = x.shape[0]
        return x.view(batch_size, self.n_assets, self.n_outputs)


# =====================================================================
# FACTORY FUNCTION
# =====================================================================
def create_ttm_model(config):
    model = TTMFinancialModel(config)
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    backbone_type = "TTM-R2 (pretrained)" if config.use_pretrained_ttm else "Optimized LSTM"

    print(f"✓ TTM Model initialized on {config.device}")
    print(f"  Backbone: {backbone_type}")
    print(f"  Financial Head: {config.n_assets} assets × {config.n_outputs} outputs")
    print("=" * 60)
    print("Model Summary")
    print("=" * 60)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Device: {config.device}")
    print("=" * 60)

    return model
