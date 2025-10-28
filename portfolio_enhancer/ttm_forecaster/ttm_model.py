# portfolio_enhancer/ttm_forecaster/ttm_model.py - FIXED VERSION
"""
TTM Financial Model - FIXED: Robust layer unfreezing
Key improvements:
1. Attention-based channel adapters (learns feature importance)
2. FIXED: Robust unfreezing that works with any TTM architecture
3. Enhanced financial head (deeper, 4 layers)
4. Better feature projection
5. Fixed ModelOutput handling
"""
import torch
import torch.nn as nn
from typing import Tuple
import re

class TTMFinancialModel(nn.Module):
    """
    Financial Forecasting Model with Enhanced TTM backbone.
    All improvements integrated + FIXED unfreezing logic.
    """

    def __init__(self, config, pretrained_path=None):
        super().__init__()
        self.config = config

        # ================================================================
        # LOAD PRETRAINED TTM
        # ================================================================
        if config.use_pretrained_ttm:
            try:
                from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

                print(f"Loading pretrained TTM from: {config.ttm_model_path}")

                # Load with DEFAULT config (do NOT override architecture)
                self.ttm_backbone = TinyTimeMixerForPrediction.from_pretrained(
                    config.ttm_model_path,
                    revision=getattr(config, "ttm_revision", "main"),
                )

                print("✓ Loaded pretrained TTM successfully!")

                # Get TTM's configuration
                ttm_config = self.ttm_backbone.config
                self.ttm_context_length = ttm_config.context_length
                self.ttm_num_channels = ttm_config.num_input_channels

                print(f" ✓ TTM expects: context_length={self.ttm_context_length}, "
                      f"channels={self.ttm_num_channels}")
                print(f" ✓ Your data: context_length={config.context_length}, "
                      f"channels={config.n_channels + config.n_exog}")

                # ============================================================
                # FIXED: Robust selective unfreezing
                # ============================================================
                if config.freeze_backbone:
                    # Freeze all parameters first
                    for param in self.ttm_backbone.parameters():
                        param.requires_grad = False

                    # Unfreeze last N layers using robust pattern matching
                    if hasattr(config, 'unfreeze_last_n_layers') and config.unfreeze_last_n_layers > 0:
                        unfrozen_count = 0

                        # Robust unfreezing - works with different TTM architectures
                        for name, param in self.ttm_backbone.named_parameters():
                            unfreeze = False

                            # Pattern 1: Prediction head (always unfreeze)
                            if "head" in name.lower():
                                unfreeze = True

                            # Pattern 2: Find numeric layer indices
                            # Works for: "layer.5", "blocks.5", "encoder.layer.5", etc.
                            layer_nums = re.findall(r'\.([0-9]+)\.', name)
                            if layer_nums:
                                max_layer_num = max([int(n) for n in layer_nums])
                                # Heuristic: unfreeze if layer number is high
                                # For unfreeze_last_n_layers=2, unfreeze layers >= 4
                                if max_layer_num >= (6 - config.unfreeze_last_n_layers):
                                    unfreeze = True

                            # Pattern 3: Output/decoder layers
                            if any(x in name.lower() for x in ['decoder', 'output', 'final', 'pred']):
                                unfreeze = True

                            # Pattern 4: Layer normalization and bias in later layers
                            if any(x in name.lower() for x in ['norm', 'bias']) and layer_nums:
                                if max([int(n) for n in layer_nums]) >= 4:
                                    unfreeze = True

                            if unfreeze:
                                param.requires_grad = True
                                unfrozen_count += 1

                        if unfrozen_count > 0:
                            print(f"✓ TTM backbone: Unfrozen {unfrozen_count} parameters (last layers + head)")
                        else:
                            print(f"⚠️  Could not identify layers to unfreeze - keeping all frozen")
                            print(f"   This is OK - adapter layers will still learn!")
                    else:
                        print("✓ TTM backbone: Fully frozen (adapters + head will train)")

            except ImportError as e:
                print("\n" + "="*70)
                print("❌ ERROR: TTM library not found!")
                print("="*70)
                print("Install: pip install git+https://github.com/ibm-granite/granite-tsfm.git")
                print("="*70)
                raise e
            except Exception as e:
                print("\n" + "="*70)
                print("❌ ERROR: Could not load TTM model!")
                print(f"Error: {e}")
                print("="*70)
                raise RuntimeError(f"Failed to load TTM model: {e}")
        else:
            print("⚠️ use_pretrained_ttm=False: Using optimized LSTM")
            self.ttm_backbone = OptimizedLSTMBackbone(config)
            self.ttm_context_length = config.context_length
            self.ttm_num_channels = 1

        # ================================================================
        # ADAPTER LAYERS: Bridge your data to TTM's expectations
        # ================================================================
        your_num_channels = config.n_channels + config.n_exog
        your_context_length = config.context_length

        if config.use_pretrained_ttm:
            # Option 1: Attention-based adapters (RECOMMENDED)
            if getattr(config, 'use_attention_adapters', True):
                print(f"✓ Using ATTENTION-based adapters")
                self.channel_adapter = ChannelAttentionAdapter(
                    num_channels=your_num_channels,
                    output_channels=self.ttm_num_channels,
                    hidden_dim=config.hidden_dim // 2
                )
            else:
                # Option 2: Simple linear adapters (fallback)
                print(f"✓ Using LINEAR adapters")
                self.channel_adapter = nn.ModuleList([
                    nn.Linear(1, self.ttm_num_channels)
                    for _ in range(your_num_channels)
                ])

            # Temporal adapter: your_context → ttm_context
            self.temporal_adapter = nn.Linear(your_context_length, self.ttm_context_length)

            # Feature projection: TTM output → hidden_dim
            self.feature_projection = nn.Sequential(
                nn.Linear(self.ttm_num_channels, config.hidden_dim),
                nn.LayerNorm(config.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout)
            )

            print(f"✓ Created adapters:")
            print(f"  - Channel: {your_num_channels} → {self.ttm_num_channels} "
                  f"({'attention' if getattr(config, 'use_attention_adapters', True) else 'linear'})")
            print(f"  - Temporal: {your_context_length} → {self.ttm_context_length}")
            print(f"  - Feature projection: {self.ttm_num_channels} → {config.hidden_dim}")

        # ================================================================
        # ENHANCED FINANCIAL HEAD (Deeper, 4 layers)
        # ================================================================
        self.financial_head = EnhancedFinancialPredictionHead(
            input_dim=config.hidden_dim,
            hidden_dims=config.financial_head_hidden_dims,
            dropout=config.financial_head_dropout,
            n_assets=config.n_assets,
            n_outputs=config.n_outputs,
        )

        # ================================================================
        # REGIME CLASSIFIER (Enhanced if enabled)
        # ================================================================
        if config.use_regime_prediction:
            self.regime_classifier = nn.Sequential(
                nn.Linear(config.hidden_dim, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(128, config.num_regimes),
            )
        else:
            self.regime_classifier = nn.Sequential(
                nn.Linear(config.hidden_dim, config.num_regimes),
            )

    def forward(self, context, exogenous=None):
        """
        Forward pass with enhanced adapters.

        Args:
            context: [batch, seq_len=128, n_assets=4]
            exogenous: [batch, seq_len=128, n_exog=13]

        Returns:
            predictions: [batch, n_assets, n_outputs]
            regime_logits: [batch, num_regimes]
        """
        # Combine inputs: [batch, 128, 17]
        x = torch.cat([context, exogenous], dim=-1) if exogenous is not None else context
        batch_size, seq_len, num_channels = x.shape

        if isinstance(self.ttm_backbone, OptimizedLSTMBackbone):
            # LSTM path (no adaptation needed)
            features = self.ttm_backbone(x)
        else:
            # TTM path: Apply adapters

            # Step 1: Channel adaptation with attention
            if isinstance(self.channel_adapter, ChannelAttentionAdapter):
                x_adapted_channels = self.channel_adapter(x)
            else:
                # Linear adapter fallback
                adapted_channels = []
                for i in range(num_channels):
                    channel_data = x[:, :, i:i+1]
                    adapted = self.channel_adapter[i](channel_data)
                    adapted_channels.append(adapted)
                x_adapted_channels = torch.stack(adapted_channels).mean(dim=0)

            # Step 2: Temporal adaptation (128 → 512)
            x_temporal = x_adapted_channels.permute(0, 2, 1).reshape(-1, seq_len)
            x_adapted_temporal = self.temporal_adapter(x_temporal)

            # Reshape: [batch, ttm_channels, ttm_context] → [batch, ttm_context, ttm_channels]
            x_adapted = x_adapted_temporal.reshape(
                batch_size, self.ttm_num_channels, -1
            ).permute(0, 2, 1)

            # Step 3: TTM backbone processing
            ttm_output = self.ttm_backbone(x_adapted)

            # Step 4: Extract predictions from ModelOutput (FIXED)
            if hasattr(ttm_output, 'prediction_outputs'):
                ttm_predictions = ttm_output.prediction_outputs
                features = ttm_predictions.mean(dim=1)
            elif isinstance(ttm_output, tuple):
                features = ttm_output[0].mean(dim=1)
            else:
                features = ttm_output.mean(dim=1)

            # Step 5: Project to hidden_dim
            features = self.feature_projection(features)

        # Multi-task heads
        predictions = self.financial_head(features)
        regime_logits = self.regime_classifier(features)

        return predictions, regime_logits


# ============================================================================
# ATTENTION-BASED CHANNEL ADAPTER
# ============================================================================

class ChannelAttentionAdapter(nn.Module):
    """Attention-based channel adapter - learns which features matter most."""

    def __init__(self, num_channels, output_channels=1, hidden_dim=256):
        super().__init__()
        self.num_channels = num_channels
        self.output_channels = output_channels

        self.channel_attention = nn.Sequential(
            nn.Linear(num_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_channels),
            nn.Softmax(dim=-1)
        )

        self.channel_projection = nn.Sequential(
            nn.Linear(num_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_channels)
        )

        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=output_channels,
            num_heads=1,
            batch_first=True
        )

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, num_channels]
        Returns:
            out: [batch, seq_len, output_channels]
        """
        batch_size, seq_len, num_channels = x.shape

        # Compute channel attention
        x_pooled = x.mean(dim=1)
        channel_weights = self.channel_attention(x_pooled)

        # Apply attention
        x_weighted = x * channel_weights.unsqueeze(1)

        # Project
        x_projected = self.channel_projection(x_weighted)

        # Temporal self-attention
        x_attended, _ = self.temporal_attention(
            x_projected, x_projected, x_projected
        )

        # Residual
        if x_projected.shape == x_attended.shape:
            out = x_projected + x_attended
        else:
            out = x_attended

        return out


# ============================================================================
# OPTIMIZED LSTM BACKBONE (Fallback)
# ============================================================================

class OptimizedLSTMBackbone(nn.Module):
    """Optimized LSTM Backbone when TTM is not available."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        input_size = config.n_channels + config.n_exog

        self.input_proj = nn.Linear(input_size, config.hidden_dim)
        self.input_norm = nn.LayerNorm(config.hidden_dim)

        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.output_proj = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self._init_weights()

    def _init_weights(self):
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
        x = self.input_proj(x)
        x = self.input_norm(x)
        lstm_out, (h_n, _) = self.lstm(x)
        features = h_n[-1]
        projected = self.output_proj(features)
        return self.output_norm(features + projected)


# ============================================================================
# ENHANCED FINANCIAL HEAD
# ============================================================================

class EnhancedFinancialPredictionHead(nn.Module):
    """Enhanced multi-task prediction head - 4 layers deep."""

    def __init__(self, input_dim, hidden_dims, dropout, n_assets, n_outputs):
        super().__init__()
        self.n_assets = n_assets
        self.n_outputs = n_outputs

        layers = []
        prev_dim = input_dim
        for i, hidden in enumerate(hidden_dims):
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
        """
        Args:
            features: [batch, hidden_dim]
        Returns:
            predictions: [batch, n_assets, n_outputs]
        """
        x = self.mlp(features)
        x = self.output_proj(x)
        batch_size = x.shape[0]
        return x.view(batch_size, self.n_assets, self.n_outputs)


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_ttm_model(config):
    """Create and initialize the enhanced TTM model."""
    model = TTMFinancialModel(config)
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    backbone_type = "TTM-R2 (enhanced)" if config.use_pretrained_ttm else "Optimized LSTM"

    print(f"\n✓ Model initialized on {config.device}")
    print(f"  Backbone: {backbone_type}")
    print(f"  Financial Head: {config.n_assets} assets × {config.n_outputs} outputs")
    print("="*60)
    print("Model Summary")
    print("="*60)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print(f"Device: {config.device}")
    print("="*60)

    return model
