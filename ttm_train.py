"""
Training script for TTM-based portfolio forecasting model - FULLY OPTIMIZED
All improvements integrated:
1. Gradient accumulation (effective batch_size=64)
2. Mixed precision training (2x faster on GPU)
3. Improved learning rate schedule (cosine with warmup)
4. Balanced multi-task loss weights
5. Regime-aware training
6. Early stopping refinement
7. Bayesian shrinkage post-processing
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import numpy as np
from tqdm import tqdm
import argparse
from dataclasses import asdict

from portfolio_enhancer.ttm_forecaster.config import TTMConfig
from portfolio_enhancer.ttm_forecaster.data_prep import create_dataloaders
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model

def calculate_ic(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Calculate Information Coefficient (Spearman correlation)."""
    from scipy.stats import spearmanr
    pred_flat = predictions.flatten()
    targ_flat = targets.flatten()
    valid_mask = ~(np.isnan(pred_flat) | np.isnan(targ_flat))
    pred_valid = pred_flat[valid_mask]
    targ_valid = targ_flat[valid_mask]
    if len(pred_valid) < 10:
        return 0.0
    ic, _ = spearmanr(pred_valid, targ_valid)
    return ic if not np.isnan(ic) else 0.0

def calculate_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Calculate Root Mean Squared Error."""
    pred_flat = predictions.flatten()
    targ_flat = targets.flatten()
    valid_mask = ~(np.isnan(pred_flat) | np.isnan(targ_flat))
    pred_valid = pred_flat[valid_mask]
    targ_valid = targ_flat[valid_mask]
    if len(pred_valid) == 0:
        return float('inf')
    return np.sqrt(np.mean((pred_valid - targ_valid) ** 2))

def apply_shrinkage(predictions: torch.Tensor, shrinkage_factor: float = 0.2) -> torch.Tensor:
    """
    Apply Bayesian shrinkage to predictions.
    Shrinks predictions toward 0 (market average) to improve out-of-sample IC.
    """
    return predictions * (1 - shrinkage_factor)


class TTMTrainer:
    """Enhanced trainer with all optimizations."""

    def __init__(self, config: TTMConfig, model, mode: str = 'full'):
        self.config = config
        self.model = model
        self.mode = mode
        self.device = config.device

        # Move model to device
        self.model = self.model.to(self.device)

        # ================================================================
        # OPTIMIZER WITH PARAMETER GROUPS
        # ================================================================
        # Different learning rates for different components
        if config.use_pretrained_ttm:
            # FIXED: Ensure no parameter overlap using set operations
            all_params = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}

            # Group 1: Adapters
            adapter_ids = {id(p) for n, p in model.named_parameters()
                           if 'adapter' in n.lower() and p.requires_grad}

            # Group 2: TTM backbone (excluding adapters)
            ttm_ids = {id(p) for n, p in model.named_parameters()
                       if 'ttm_backbone' in n and 'adapter' not in n.lower() and p.requires_grad}

            # Group 3: Everything else
            head_ids = set(all_params.keys()) - adapter_ids - ttm_ids

            # Convert to parameter lists
            adapter_params = [all_params[i][1] for i in adapter_ids]
            ttm_params = [all_params[i][1] for i in ttm_ids]
            head_params = [all_params[i][1] for i in head_ids]

            self.optimizer = AdamW([
                {'params': ttm_params, 'lr': config.learning_rate * 0.1},
                {'params': adapter_params, 'lr': config.learning_rate * 0.5},
                {'params': head_params, 'lr': config.learning_rate},
            ], weight_decay=config.weight_decay)

            print(f"✓ Optimizer: TTM({len(ttm_params)}), Adapters({len(adapter_params)}), Head({len(head_params)})")

        else:
            self.optimizer = AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay
            )

        # ================================================================
        # LEARNING RATE SCHEDULER WITH WARMUP
        # ================================================================
        if config.use_warmup:
            # Warmup function
            def warmup_lambda(epoch):
                if epoch < config.warmup_epochs:
                    return (epoch + 1) / config.warmup_epochs
                return 1.0

            self.warmup_scheduler = LambdaLR(self.optimizer, lr_lambda=warmup_lambda)

            # Main scheduler (cosine annealing)
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=15,
                T_mult=2,
                eta_min=config.learning_rate * 0.01
            )

            print(f"✓ LR Schedule: Warmup ({config.warmup_epochs} epochs) + Cosine Annealing")
        else:
            self.warmup_scheduler = None
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=10,
                T_mult=2,
                eta_min=config.learning_rate * 0.01
            )

        # ================================================================
        # MIXED PRECISION TRAINING
        # ================================================================
        self.scaler = GradScaler() if config.use_amp else None
        if config.use_amp:
            print(f"✓ Mixed Precision: Enabled (2x speedup on GPU)")

        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()

        # Best metrics
        self.best_ic = -np.inf
        self.best_epoch = 0
        self.patience_counter = 0

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir) / mode
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"TTM Trainer initialized in {mode.upper()} mode")
        print(f"Loss: Multi-task (BALANCED weights)")
        print(f"Gradient accumulation: {config.gradient_accumulation_steps}x")
        print(f"{'='*70}")

    def compute_multi_task_loss(self, predictions, target, regime_logits=None, regime_labels=None):
        """
        Enhanced multi-task loss with balanced weights.

        predictions shape: [batch, assets, 5]
        - Index 0: Mean prediction
        - Index 1: p10 (10th percentile)
        - Index 2: p50 (median)
        - Index 3: p90 (90th percentile)
        - Index 4: Sharpe ratio

        target shape: [batch, assets]
        """
        # ================================================================
        # MAIN LOSS: Mean prediction vs actual returns
        # ================================================================
        loss_mean = self.mse_loss(predictions[..., 0], target)

        # ================================================================
        # QUANTILE LOSSES (Enhanced targets)
        # ================================================================
        # p10: Lower bound (should be below actual with 90% probability)
        target_p10 = target * 0.85
        loss_p10 = self.mse_loss(predictions[..., 1], target_p10)

        # p90: Upper bound (should be above actual with 90% probability)
        target_p90 = target * 1.15
        loss_p90 = self.mse_loss(predictions[..., 3], target_p90)

        # p50: Median should align with mean
        loss_p50 = self.mse_loss(predictions[..., 2], predictions[..., 0].detach())

        # ================================================================
        # SHARPE LOSS (Critical for portfolio optimization!)
        # ================================================================
        # Target Sharpe: sign of return * magnitude
        target_sharpe = torch.sign(target) * torch.abs(target) / (torch.abs(target) + 1e-3)
        loss_sharpe = self.mse_loss(predictions[..., 4], target_sharpe)

        # ================================================================
        # REGIME LOSS (if enabled)
        # ================================================================
        loss_regime = 0.0
        if self.config.use_regime_prediction and regime_logits is not None and regime_labels is not None:
            loss_regime = self.ce_loss(regime_logits, regime_labels.squeeze(-1))

            # Regime-weighted return loss
            regime_probs = torch.softmax(regime_logits, dim=1)
            regime_uncertainty = -(regime_probs * torch.log(regime_probs + 1e-8)).sum(dim=1)

            # Weight loss more when regime is uncertain
            loss_mean = (loss_mean + loss_mean * regime_uncertainty.mean() * 0.5)

        # ================================================================
        # COMBINED LOSS with BALANCED weights
        # ================================================================
        total_loss = (
            self.config.loss_weight_return * loss_mean +       # 2.0
            self.config.loss_weight_quantile * loss_p10 +      # 1.0 (increased)
            self.config.loss_weight_quantile * loss_p90 +      # 1.0 (increased)
            self.config.loss_weight_quantile * 0.5 * loss_p50 +  # 0.5
            self.config.loss_weight_sharpe * loss_sharpe +     # 1.0 (doubled!)
            self.config.loss_weight_regime * loss_regime       # 0.3 (increased)
        )

        return total_loss, {
            'loss_mean': loss_mean.item() if isinstance(loss_mean, torch.Tensor) else loss_mean,
            'loss_p10': loss_p10.item(),
            'loss_p90': loss_p90.item(),
            'loss_p50': loss_p50.item(),
            'loss_sharpe': loss_sharpe.item(),
            'loss_regime': loss_regime.item() if isinstance(loss_regime, torch.Tensor) else 0.0,
        }

    def train_epoch(self, train_loader):
        """Train for one epoch with gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        nan_batches = 0
        loss_components = {
            'loss_mean': 0, 'loss_p10': 0, 'loss_p90': 0,
            'loss_p50': 0, 'loss_sharpe': 0, 'loss_regime': 0
        }

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}/{self.config.num_epochs}")

        # Zero gradients at start
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            context = batch['context'].to(self.device)
            exogenous = batch['exogenous'].to(self.device)
            target = batch['target'].to(self.device)
            regime = batch['regime'].to(self.device)

            # Check for NaN
            if torch.isnan(context).any() or torch.isnan(exogenous).any() or torch.isnan(target).any():
                nan_batches += 1
                continue

            # ============================================================
            # MIXED PRECISION FORWARD PASS
            # ============================================================
            with autocast(enabled=self.config.use_amp):
                predictions, regime_logits = self.model(context, exogenous)

                # Check for NaN
                if torch.isnan(predictions).any():
                    nan_batches += 1
                    continue

                # Compute loss
                loss, loss_dict = self.compute_multi_task_loss(
                    predictions, target, regime_logits, regime
                )

                # Scale loss by accumulation steps
                loss = loss / self.config.gradient_accumulation_steps

            # Check loss validity
            if torch.isnan(loss) or torch.isinf(loss):
                nan_batches += 1
                continue

            # ============================================================
            # BACKWARD PASS
            # ============================================================
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # ============================================================
            # OPTIMIZER STEP (every N batches)
            # ============================================================
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.config.gradient_clip_val > 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip_val
                    )

                # Optimizer step
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()

            # Accumulate metrics
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            num_batches += 1
            for key in loss_components:
                loss_components[key] += loss_dict[key]

            pbar.set_postfix({'loss': loss.item() * self.config.gradient_accumulation_steps})

        if nan_batches > 0:
            print(f"\n⚠️  Skipped {nan_batches} batches due to NaN values")

        avg_loss = total_loss / num_batches if num_batches > 0 else float('nan')
        for key in loss_components:
            loss_components[key] /= num_batches if num_batches > 0 else 1

        return avg_loss, loss_components

    def validate(self, val_loader):
        """Validate with optional shrinkage."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                context = batch['context'].to(self.device)
                exogenous = batch['exogenous'].to(self.device)
                target = batch['target'].to(self.device)
                regime = batch['regime'].to(self.device)

                if torch.isnan(context).any() or torch.isnan(exogenous).any():
                    continue

                with autocast(enabled=self.config.use_amp):
                    predictions, regime_logits = self.model(context, exogenous)

                if torch.isnan(predictions).any():
                    continue

                # Apply Bayesian shrinkage (if enabled)
                if self.config.use_shrinkage:
                    predictions_shrunk = apply_shrinkage(
                        predictions,
                        self.config.shrinkage_factor
                    )
                else:
                    predictions_shrunk = predictions

                loss, _ = self.compute_multi_task_loss(
                    predictions_shrunk, target, regime_logits, regime
                )

                if not torch.isnan(loss):
                    total_loss += loss.item()

                # Store mean predictions for IC
                all_predictions.append(predictions_shrunk[..., 0].cpu().numpy())
                all_targets.append(target.cpu().numpy())

        # Calculate metrics
        if len(all_predictions) > 0:
            all_predictions = np.concatenate(all_predictions)
            all_targets = np.concatenate(all_targets)
            avg_loss = total_loss / len(val_loader)
            ic = calculate_ic(all_predictions, all_targets)
            rmse = calculate_rmse(all_predictions, all_targets)
        else:
            avg_loss = float('nan')
            ic = 0.0
            rmse = float('nan')

        return {'loss': avg_loss, 'ic': ic, 'rmse': rmse}

    def train(self, train_loader, val_loader):
        """Full training loop."""
        print(f"\n{'='*70}")
        print(f"Starting training for {self.config.num_epochs} epochs")
        print(f"Mode: {self.mode}")
        print(f"Loss: Multi-task (BALANCED)")
        print(f"Early stopping patience: {self.config.early_stopping_patience}")
        print(f"Gradient accumulation: {self.config.gradient_accumulation_steps}x")
        print(f"Mixed precision: {'✓' if self.config.use_amp else '✗'}")
        print(f"Bayesian shrinkage: {'✓' if self.config.use_shrinkage else '✗'}")
        print(f"{'='*70}\n")

        for epoch in range(1, self.config.num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_loss, loss_components = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.validate(val_loader)

            # Update learning rate
            if self.warmup_scheduler and epoch <= self.config.warmup_epochs:
                self.warmup_scheduler.step()
            else:
                self.scheduler.step()

            # Log
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\nEpoch {epoch}/{self.config.num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  ├─ Mean:   {loss_components['loss_mean']:.4f}")
            print(f"  ├─ p10:    {loss_components['loss_p10']:.4f}")
            print(f"  ├─ p90:    {loss_components['loss_p90']:.4f}")
            print(f"  ├─ p50:    {loss_components['loss_p50']:.4f}")
            print(f"  ├─ Sharpe: {loss_components['loss_sharpe']:.4f}")
            print(f"  └─ Regime: {loss_components['loss_regime']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | IC: {val_metrics['ic']:.4f} | RMSE: {val_metrics['rmse']:.4f}")
            print(f"  LR: {current_lr:.6f}")

            # Save best model
            if val_metrics['ic'] > self.best_ic and not np.isnan(val_metrics['ic']):
                self.best_ic = val_metrics['ic']
                self.best_epoch = epoch
                self.patience_counter = 0

                checkpoint_path = self.checkpoint_dir / f"best_model_{self.mode}.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'best_ic': self.best_ic,
                    'val_metrics': val_metrics,
                    'config': asdict(self.config)
                }, checkpoint_path)

                print(f"  ✓ New best IC: {val_metrics['ic']:.4f} (saved)")
            else:
                self.patience_counter += 1
                print(f"  No improvement (patience: {self.patience_counter}/{self.config.early_stopping_patience})")

            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch}")
                print(f"Best IC: {self.best_ic:.4f} at epoch {self.best_epoch}")
                break

            print()

        print(f"\n{'='*70}")
        print(f"Training complete!")
        print(f"Best IC: {self.best_ic:.4f} at epoch {self.best_epoch}")
        print(f"{'='*70}\n")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='full', choices=['full', 'regime', 'asset'])
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()

    # Load config
    config = TTMConfig()
    if args.epochs:
        config.num_epochs = args.epochs

    print("="*60)
    print("Loading data...")
    print("="*60)

    # Create dataloaders
    train_loader, val_loader, test_loader, train_dataset = create_dataloaders(config)

    if len(val_loader.dataset) == 0:
        print("\n⚠️  WARNING: Validation dataset is empty!")
        return

    # Initialize model
    print(f"{'='*60}")
    print(f"Initializing enhanced TTM model...")
    print(f"  Assets: {config.n_assets}")
    print(f"  Exogenous: {config.n_exog} (ENHANCED: +7 technical features)")
    print(f"  Context: {config.context_length} (OPTIMIZED: reduced from 256)")
    print(f"  Outputs: {config.n_outputs}")
    print(f"{'='*60}\n")

    model = create_ttm_model(config)

    # Create trainer
    trainer = TTMTrainer(config, model, mode=args.mode)

    # Train
    trainer.train(train_loader, val_loader)

if __name__ == "__main__":
    main()
