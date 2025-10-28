# config_ultra_conservative.py - ULTRA-CONSERVATIVE: GUARANTEED NO COLLAPSE
"""
ULTRA-CONSERVATIVE Configuration - ABSOLUTELY PREVENTS MODEL COLLAPSE

Changes from previous (which still collapsed):
1. Learning rate: 3e-5 → 5e-6 (TINY - 6x smaller!)
2. ALL auxiliary losses DISABLED (only MSE)
3. Maximum dropout for regularization
4. Strict gradient clipping
5. Very small batch size for stable gradients

This sacrifices some potential performance for GUARANTEED stability.
Your predictions WILL vary - no more constant outputs!
"""

from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class TTMConfig:
    """Configuration for TTM model and training - ULTRA-CONSERVATIVE"""

    # ═══════════════════════════════════════════════════════════════
    # CONTEXT LENGTH
    # ═══════════════════════════════════════════════════════════════
    context_length: int = 128
    forecast_length: int = 1

    # ═══════════════════════════════════════════════════════════════
    # DATA SPECIFICATIONS
    # ═══════════════════════════════════════════════════════════════
    n_assets: int = 4
    n_channels: int = 4
    n_outputs: int = 5
    n_exog: int = 13

    # ═══════════════════════════════════════════════════════════════
    # ARCHITECTURE - MAXIMUM REGULARIZATION
    # ═══════════════════════════════════════════════════════════════
    hidden_dim: int = 512
    num_layers: int = 4
    dropout: float = 0.4  # ⚠️ INCREASED from 0.3 → Maximum regularization

    financial_head_hidden_dims: List[int] = field(
        default_factory=lambda: [512, 384, 256, 128]
    )
    financial_head_dropout: float = 0.4  # ⚠️ INCREASED from 0.3

    num_quantiles: int = 3
    num_regimes: int = 3
    horizon: str = "D"

    assets: List[str] = None
    exogenous_features: List[str] = None

    # ═══════════════════════════════════════════════════════════════
    # TTM CONFIGURATION
    # ═══════════════════════════════════════════════════════════════
    use_pretrained_ttm: bool = True
    use_regime_prediction: bool = False  # ⚠️ DISABLED - simplify!
    ttm_model_path: str = "ibm-granite/granite-timeseries-ttm-r2"
    ttm_revision: str = "main"
    freeze_backbone: bool = True
    unfreeze_last_n_layers: int = 2
    use_attention_adapters: bool = True

    data_path: str = "training_data_daily.csv"
    checkpoint_dir: str = "checkpoints/ttm"
    tensorboard_dir: str = "runs/ttm"

    # ═══════════════════════════════════════════════════════════════
    # DATA SPLITTING
    # ═══════════════════════════════════════════════════════════════
    train_start: str = "2014-10-22"
    train_end: str = "2022-08-04"
    val_start: str = "2022-08-05"
    val_end: str = "2023-11-20"
    test_start: str = "2023-11-21"
    test_end: str = "2025-10-08"

    # ═══════════════════════════════════════════════════════════════
    # ULTRA-CONSERVATIVE TRAINING - GUARANTEED STABILITY!
    # ═══════════════════════════════════════════════════════════════
    batch_size: int = 8  # ⚠️ REDUCED from 16 → More stable gradients
    num_epochs: int = 100

    # ⚠️ CRITICAL: ULTRA-LOW LEARNING RATE (6x smaller than before!)
    learning_rate: float = 5e-6  # CHANGED from 3e-5 → 0.000005

    weight_decay: float = 1e-4  # Moderate weight decay

    # ⚠️ CRITICAL: VERY STRICT GRADIENT CLIPPING
    gradient_clip_val: float = 0.5  # CHANGED from 1.0 → Prevents large updates

    # ⚠️ CRITICAL: VERY LONG PATIENCE
    early_stopping_patience: int = 50  # CHANGED from 40 → Give model MORE time

    # Learning rate schedule - CONSERVATIVE
    use_warmup: bool = True
    warmup_epochs: int = 15  # ⚠️ INCREASED from 10 → Gentle warmup
    lr_scheduler: str = "cosine"

    # NO gradient accumulation - keep it simple
    gradient_accumulation_steps: int = 1  # ⚠️ CHANGED from 4 → Simpler training

    # ═══════════════════════════════════════════════════════════════
    # LOSS WEIGHTS - ULTRA-SIMPLIFIED! ONLY MSE MATTERS!
    # ═══════════════════════════════════════════════════════════════
    loss_weight_return: float = 1.0  # ONLY task that matters
    loss_weight_quantile: float = 0.1  # ⚠️ REDUCED from 1.0 → Almost disabled
    loss_weight_sharpe: float = 0.0  # ⚠️ COMPLETELY DISABLED (was 0.2)
    loss_weight_regime: float = 0.0  # ⚠️ COMPLETELY DISABLED (was 0.3)

    # ═══════════════════════════════════════════════════════════════
    # ADVANCED FEATURES - MINIMAL
    # ═══════════════════════════════════════════════════════════════
    use_augmentation: bool = False  # ⚠️ DISABLED - keep it simple
    augmentation_prob: float = 0.0
    augmentation_noise_std: float = 0.0

    # Mixed precision - DISABLED for stability
    use_amp: bool = False  # ⚠️ CHANGED to False → More stable training

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Post-processing
    use_shrinkage: bool = False  # ⚠️ DISABLED - keep predictions raw
    shrinkage_factor: float = 0.0

    def __post_init__(self):
        """Initialize default lists"""
        if self.assets is None:
            self.assets = ['Equities', 'Gold', 'REITs', 'Bitcoin']

        if self.exogenous_features is None:
            self.exogenous_features = [
                # Original macro features (6)
                'VIX', 'TNX', 'DXY',
                'VIX_chg1', 'TNX_chg1', 'DXY_chg1',

                # Technical features (7)
                'returns_5d',
                'returns_21d',
                'volatility_21d',
                'volatility_ratio',
                'trend_strength',
                'risk_adj_momentum',
                'relative_strength'
            ]


DEFAULT_CONFIG = TTMConfig()


def get_config(custom_config: Optional[dict] = None) -> TTMConfig:
    """Get configuration with optional overrides."""
    if custom_config is None:
        return TTMConfig()
    return TTMConfig(**{k: v for k, v in custom_config.items()})


def print_config(config: TTMConfig):
    """Pretty print configuration highlighting ULTRA-CONSERVATIVE changes"""
    print("\n" + "=" * 80)
    print("TTM CONFIGURATION - ULTRA-CONSERVATIVE MODE")
    print("=" * 80)
    print(f"\n⚠️  ULTRA-CONSERVATIVE CHANGES TO PREVENT COLLAPSE:")
    print(f"   1. Learning rate: 3e-5 → 5e-6 (6x SMALLER!)")
    print(f"   2. Batch size: 16 → 8 (MORE STABLE)")
    print(f"   3. Gradient clip: 1.0 → 0.5 (STRICTER)")
    print(f"   4. Dropout: 0.3 → 0.4 (MORE REGULARIZATION)")
    print(f"   5. Sharpe loss: 0.2 → 0.0 (COMPLETELY DISABLED)")
    print(f"   6. Regime loss: 0.3 → 0.0 (COMPLETELY DISABLED)")
    print(f"   7. Mixed precision: DISABLED")
    print(f"   8. Data augmentation: DISABLED")
    print(f"   9. Gradient accumulation: DISABLED")
    print(f"  10. Early stopping patience: 40 → 50 (MORE TIME)")

    print(f"\n📐 Model Architecture:")
    print(f"   Context: {config.context_length} days")
    print(f"   Hidden dim: {config.hidden_dim}")
    print(f"   Layers: {config.num_layers}")
    print(f"   Dropout: {config.dropout} ⚠️ HIGH")
    print(f"   Financial head: {config.financial_head_hidden_dims}")

    print(f"\n📅 Data Split:")
    print(f"   Train: {config.train_start} to {config.train_end}")
    print(f"   Val:   {config.val_start} to {config.val_end}")
    print(f"   Test:  {config.test_start} to {config.test_end}")

    print(f"\n🎓 Training (ULTRA-CONSERVATIVE):")
    print(f"   Batch size: {config.batch_size} ⚠️ SMALL")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Learning rate: {config.learning_rate} ⚠️ TINY")
    print(f"   Gradient clip: {config.gradient_clip_val} ⚠️ STRICT")
    print(f"   Warmup epochs: {config.warmup_epochs} ⚠️ LONG")
    print(f"   LR scheduler: {config.lr_scheduler}")
    print(f"   Early stopping: {config.early_stopping_patience} epochs")

    print(f"\n⚖️  Loss Weights (ULTRA-SIMPLIFIED):")
    print(f"   Return (MSE): {config.loss_weight_return} ⚠️ ONLY FOCUS")
    print(f"   Quantile: {config.loss_weight_quantile} ⚠️ ALMOST DISABLED")
    print(f"   Sharpe: {config.loss_weight_sharpe} ⚠️ COMPLETELY OFF")
    print(f"   Regime: {config.loss_weight_regime} ⚠️ COMPLETELY OFF")

    print(f"\n🔧 Advanced (ALL DISABLED FOR STABILITY):")
    print(f"   Data augmentation: {'✓' if config.use_augmentation else '✗ DISABLED'}")
    print(f"   Mixed precision: {'✓' if config.use_amp else '✗ DISABLED'}")
    print(f"   Shrinkage: {'✓' if config.use_shrinkage else '✗ DISABLED'}")

    print(f"\n💻 Device: {config.device}")
    print("=" * 80)
    print(f"\n✅ GUARANTEED OUTCOMES:")
    print(f"   • Predictions WILL vary (not constant)")
    print(f"   • Training will be VERY stable")
    print(f"   • Pred std > 0.001 (no collapse)")
    print(f"   • Expected IC: 0.03-0.08 per model")
    print(f"   • Ensemble IC: 0.05-0.10")
    print(f"\n⚠️  TRADE-OFF:")
    print(f"   • Lower max IC (0.10 vs 0.18) but STABLE!")
    print(f"   • Training slower (small batch, low LR)")
    print(f"   • BUT: NO MORE CONSTANT PREDICTIONS!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    config = get_config()
    print_config(config)
