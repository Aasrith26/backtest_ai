"""
Training script for TTM-based portfolio forecasting model.
FIXED VERSION - Includes proper checkpoint saving and NaN detection.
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
from portfolio_enhancer.ttm_forecaster.ttm_model import TTMFinancialModel


def calculate_ic(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Calculate Information Coefficient (Spearman correlation)."""
    from scipy.stats import spearmanr

    # Flatten arrays
    pred_flat = predictions.flatten()
    targ_flat = targets.flatten()

    # Remove NaN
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
    """Trainer class for TTM model."""

    def __init__(self, config: TTMConfig, model: TTMFinancialModel, mode: str = 'full'):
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
        print(f"{'='*70}")

    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        nan_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch}/{self.config.num_epochs}")

        for batch_idx, batch in enumerate(pbar):
            context = batch['context'].to(self.device)
            exogenous = batch['exogenous'].to(self.device)
            target = batch['target'].to(self.device)
            regime = batch['regime'].to(self.device)

            # ================================================================
            # CRITICAL FIX: NaN DETECTION
            # ================================================================
            # Check for NaN in inputs
            if torch.isnan(context).any():
                print(f"\n⚠️  NaN detected in context at batch {batch_idx}")
                nan_batches += 1
                continue

            if torch.isnan(exogenous).any():
                print(f"\n⚠️  NaN detected in exogenous at batch {batch_idx}")
                nan_batches += 1
                continue

            if torch.isnan(target).any():
                print(f"\n⚠️  NaN detected in target at batch {batch_idx}")
                nan_batches += 1
                continue

            # Forward pass
            self.optimizer.zero_grad()

            predictions, regime_logits = self.model(context, exogenous)

            # Check for NaN in outputs
            if torch.isnan(predictions).any():
                print(f"\n⚠️  NaN detected in predictions at batch {batch_idx}")
                print(f"   Context range: [{context.min():.4f}, {context.max():.4f}]")
                print(f"   Exog range: [{exogenous.min():.4f}, {exogenous.max():.4f}]")
                nan_batches += 1
                continue

            # Calculate losses
            mse_loss = self.mse_loss(predictions, target)

            if self.config.use_regime_prediction and regime_logits is not None:
                regime_loss = self.ce_loss(regime_logits, regime.squeeze())
                loss = mse_loss + 0.1 * regime_loss
            else:
                loss = mse_loss

            # Check loss is valid
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n⚠️  Invalid loss at batch {batch_idx}: {loss.item()}")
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

            pbar.set_postfix({'loss': loss.item()})

        if nan_batches > 0:
            print(f"\n⚠️  Skipped {nan_batches} batches due to NaN values")

        avg_loss = total_loss / num_batches if num_batches > 0 else float('nan')
        return avg_loss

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

                # Skip batch if NaN
                if torch.isnan(context).any() or torch.isnan(exogenous).any():
                    continue

                predictions, regime_logits = self.model(context, exogenous)

                # Skip if prediction is NaN
                if torch.isnan(predictions).any():
                    continue

                loss = self.mse_loss(predictions, target)

                if not torch.isnan(loss):
                    total_loss += loss.item()
                    all_predictions.append(predictions.cpu().numpy())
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
        print(f"Early stopping patience: {self.config.early_stopping_patience}")
        print(f"{'='*70}\n")

        for epoch in range(1, self.config.num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(train_loader)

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
            print(f"  Val Loss: {val_metrics['loss']:.4f} | IC: {val_metrics['ic']:.4f} | RMSE: {val_metrics['rmse']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Save best model
            if val_metrics['ic'] > self.best_ic and not np.isnan(val_metrics['ic']):
                self.best_ic = val_metrics['ic']
                self.best_epoch = epoch
                self.patience_counter = 0

                # ============================================================
                # CRITICAL FIX: PROPER CHECKPOINT SAVING
                # ============================================================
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

    # Initialize model
    num_assets = train_dataset.returns.shape[1]
    num_exog = train_dataset.exogenous.shape[1]

    print(f"{'='*60}")
    print(f"Initializing TTM model...")
    print(f"  Assets: {num_assets}")
    print(f"  Exogenous features: {num_exog}")
    print(f"  Context length: {config.context_length}")
    print(f"{'='*60}\n")

    model = TTMFinancialModel(config, num_assets, num_exog)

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
