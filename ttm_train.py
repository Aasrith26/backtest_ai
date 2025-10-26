"""
Training script for TTM-based portfolio forecasting model.
MULTI-TASK LOSS VERSION - Trains on all 5 outputs (mean, p10, p50, p90, sharpe)
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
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


class TTMTrainer:
    """Trainer class for TTM model with multi-task loss."""

    def __init__(self, config: TTMConfig, model, mode: str = 'full'):
        self.config = config
        self.model = model
        self.mode = mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Move model to device
        self.model = self.model.to(self.device)

        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Setup scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=config.learning_rate * 0.01
        )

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
        print(f"Loss: Multi-task (mean + quantiles + sharpe)")
        print(f"{'='*70}")

    def compute_multi_task_loss(self, predictions, target):
        """
        Compute multi-task loss using all 5 outputs.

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
        # AUXILIARY LOSS 1: Quantiles (p10, p90) as uncertainty bounds
        # ================================================================
        # p10 should be lower than actual (95% confidence: actual > p10)
        # p90 should be higher than actual (95% confidence: actual < p90)

        # Target for p10: actual - 0.5*std (conservative lower bound)
        target_p10 = target * 0.85  # Lower bound (15% below)
        loss_p10 = self.mse_loss(predictions[..., 1], target_p10)

        # Target for p90: actual + 0.5*std (conservative upper bound)
        target_p90 = target * 1.15  # Upper bound (15% above)
        loss_p90 = self.mse_loss(predictions[..., 3], target_p90)

        # ================================================================
        # AUXILIARY LOSS 2: p50 (median) should be close to mean
        # ================================================================
        # Median should be similar to mean for symmetric distributions
        loss_p50 = self.mse_loss(predictions[..., 2], predictions[..., 0])

        # ================================================================
        # AUXILIARY LOSS 3: Sharpe ratio prediction
        # ================================================================
        # Target Sharpe: calculate from rolling window
        # For now, use simple target based on return magnitude
        # Positive returns should have positive sharpe, vice versa
        target_sharpe = torch.sign(target) * 0.5  # Sharpe between -0.5 and +0.5
        loss_sharpe = self.mse_loss(predictions[..., 4], target_sharpe)

        # ================================================================
        # COMBINED LOSS with weights
        # ================================================================
        # Main objective: predict mean correctly
        # Secondary: quantify uncertainty and predict sharpe

        total_loss = (
            1.0 * loss_mean +        # Main: Mean prediction (highest weight)
            0.3 * loss_p10 +         # Auxiliary: Lower quantile
            0.3 * loss_p90 +         # Auxiliary: Upper quantile
            0.2 * loss_p50 +         # Auxiliary: Median consistency
            0.2 * loss_sharpe        # Auxiliary: Sharpe prediction
        )

        return total_loss, {
            'loss_mean': loss_mean.item(),
            'loss_p10': loss_p10.item(),
            'loss_p90': loss_p90.item(),
            'loss_p50': loss_p50.item(),
            'loss_sharpe': loss_sharpe.item(),
        }

    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        nan_batches = 0
        loss_components = {'loss_mean': 0, 'loss_p10': 0, 'loss_p90': 0, 'loss_p50': 0, 'loss_sharpe': 0}

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}/{self.config.num_epochs}")

        for batch_idx, batch in enumerate(pbar):
            context = batch['context'].to(self.device)
            exogenous = batch['exogenous'].to(self.device)
            target = batch['target'].to(self.device)
            regime = batch['regime'].to(self.device)

            # Check for NaN in inputs
            if torch.isnan(context).any() or torch.isnan(exogenous).any() or torch.isnan(target).any():
                nan_batches += 1
                continue

            # Forward pass
            self.optimizer.zero_grad()
            predictions, regime_logits = self.model(context, exogenous)

            # Check for NaN in outputs
            if torch.isnan(predictions).any():
                nan_batches += 1
                continue

            # ================================================================
            # MULTI-TASK LOSS COMPUTATION
            # ================================================================
            loss, loss_dict = self.compute_multi_task_loss(predictions, target)

            # Add regime prediction loss if applicable
            if self.config.use_regime_prediction and regime_logits is not None:
                regime_loss = self.ce_loss(regime_logits, regime.squeeze())
                loss = loss + 0.1 * regime_loss

            # Check loss is valid
            if torch.isnan(loss) or torch.isinf(loss):
                nan_batches += 1
                continue

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.config.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_val
                )

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            # Accumulate loss components
            for key in loss_components:
                loss_components[key] += loss_dict[key]

            pbar.set_postfix({'loss': loss.item()})

        if nan_batches > 0:
            print(f"\n⚠️  Skipped {nan_batches} batches due to NaN values")

        avg_loss = total_loss / num_batches if num_batches > 0 else float('nan')

        # Average loss components
        for key in loss_components:
            loss_components[key] /= num_batches if num_batches > 0 else 1

        return avg_loss, loss_components

    def validate(self, val_loader):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                context = batch['context'].to(self.device)
                exogenous = batch['exogenous'].to(self.device)
                target = batch['target'].to(self.device)

                if torch.isnan(context).any() or torch.isnan(exogenous).any():
                    continue

                predictions, regime_logits = self.model(context, exogenous)

                if torch.isnan(predictions).any():
                    continue

                # ================================================================
                # USE MEAN PREDICTION (index 0) FOR EVALUATION
                # ================================================================
                loss, _ = self.compute_multi_task_loss(predictions, target)

                if not torch.isnan(loss):
                    total_loss += loss.item()
                    # Store mean predictions for IC calculation
                    all_predictions.append(predictions[..., 0].cpu().numpy())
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

        return {
            'loss': avg_loss,
            'ic': ic,
            'rmse': rmse
        }

    def train(self, train_loader, val_loader):
        """Full training loop."""
        print(f"\n{'='*70}")
        print(f"Starting training for {self.config.num_epochs} epochs")
        print(f"Mode: {self.mode}")
        print(f"Loss: Multi-task (mean + quantiles + sharpe)")
        print(f"Early stopping patience: {self.config.early_stopping_patience}")
        print(f"{'='*70}\n")

        for epoch in range(1, self.config.num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_loss, loss_components = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.validate(val_loader)

            # Print progress
            print(f"\nValidation - Loss: {val_metrics['loss']:.4f} | IC: {val_metrics['ic']:.4f} | RMSE: {val_metrics['rmse']:.4f}\n")

            # Scheduler step
            if self.scheduler:
                self.scheduler.step()

            # Log
            print(f"Epoch {epoch}/{self.config.num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"    ├─ Mean: {loss_components['loss_mean']:.4f}")
            print(f"    ├─ p10:  {loss_components['loss_p10']:.4f}")
            print(f"    ├─ p90:  {loss_components['loss_p90']:.4f}")
            print(f"    ├─ p50:  {loss_components['loss_p50']:.4f}")
            print(f"    └─ Sharpe: {loss_components['loss_sharpe']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | IC: {val_metrics['ic']:.4f} | RMSE: {val_metrics['rmse']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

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
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'best_ic': self.best_ic,
                    'val_metrics': val_metrics,
                    'config': asdict(self.config)
                }, checkpoint_path)

                print(f"  ✓ New best IC: {val_metrics['ic']:.4f} (saved to {checkpoint_path})")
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

    # Override epochs if specified
    if args.epochs:
        config.num_epochs = args.epochs

    print("="*60)
    print("Loading data...")
    print("="*60)

    # Create dataloaders
    train_loader, val_loader, test_loader, train_dataset = create_dataloaders(config)

    # Check if validation/test loaders are empty
    if len(val_loader.dataset) == 0:
        print("\n⚠️  WARNING: Validation dataset is empty!")
        print("   Reduce context_length in config.py")
        return

    # Initialize model
    print(f"{'='*60}")
    print(f"Initializing TTM model...")
    print(f"  Assets: {config.n_assets}")
    print(f"  Exogenous features: {config.n_exog}")
    print(f"  Context length: {config.context_length}")
    print(f"  Outputs: {config.n_outputs}")
    print(f"{'='*60}\n")

    model = create_ttm_model(config)

    # Print model summary
    print(f"\n{'='*60}")
    print("Model Summary:")
    print(f"{'='*60}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"{'='*60}\n")

    # Create trainer
    trainer = TTMTrainer(config, model, mode=args.mode)

    # Train
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
