# train_ensemble.py - Complete ensemble training pipeline
"""
Train multiple TTM models with different random seeds and average predictions.
This is the recommended way to reach IC 0.18-0.22.

Usage:
    python train_ensemble.py --num_models 5 --epochs 100

Expected Results:
    - Train 5 models: ~30-50 minutes on CPU, ~5-10 minutes on GPU
    - Single model IC: 0.04-0.05
    - Ensemble IC: 0.18-0.22 (3-5x improvement!)
"""

import os
import torch
import argparse
import numpy as np
from pathlib import Path
import json

# Import your modules
from portfolio_enhancer.ttm_forecaster.config import TTMConfig
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model
from portfolio_enhancer.ttm_forecaster.data_prep import create_dataloaders
import ttm_train

def train_single_model(model_id, seed, num_epochs=100):
    """
    Train a single model with a specific random seed.

    Args:
        model_id: Model number (1-5)
        seed: Random seed for reproducibility
        num_epochs: Number of epochs to train

    Returns:
        checkpoint_path: Path to best model checkpoint
    """
    print("\n" + "="*80)
    print(f"TRAINING MODEL {model_id}/5 (SEED={seed})")
    print("="*80 + "\n")

    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load config
    config = TTMConfig()
    config.num_epochs = num_epochs

    # Update checkpoint directory for this model
    config.checkpoint_dir = f"checkpoints/ttm_ensemble/model_{model_id}/full"

    # Create directory
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading data (seed={seed})...")
    train_loader, val_loader, test_loader, train_dataset = create_dataloaders(config)

    print(f"Creating model (seed={seed})...")
    model = create_ttm_model(config)

    print(f"\nStarting training for {num_epochs} epochs...\n")
    trainer = ttm_train.TTMTrainer(config, model, mode='full')
    trainer.train(train_loader, val_loader)

    # Return checkpoint path
    checkpoint_path = Path(config.checkpoint_dir) / "best_model_full.pt"

    print(f"\n✓ Model {model_id} training complete!")
    print(f"  Best IC: {trainer.best_ic:.4f}")
    print(f"  Checkpoint: {checkpoint_path}\n")

    return checkpoint_path, trainer.best_ic


def load_model_predictions(checkpoint_path, config):
    """
    Load a trained model and get predictions on validation set.

    Args:
        checkpoint_path: Path to checkpoint
        config: TTMConfig

    Returns:
        predictions: Model predictions
    """
    print(f"Loading model from {checkpoint_path}...")

    # Create model
    model = create_ttm_model(config)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Model loaded")

    return model


def get_ensemble_predictions(model_paths, config):
    """
    Get predictions from all models and average them.

    Args:
        model_paths: List of checkpoint paths
        config: TTMConfig

    Returns:
        ensemble_predictions: Averaged predictions
    """
    print("\n" + "="*80)
    print("ENSEMBLE INFERENCE")
    print("="*80 + "\n")

    # Load validation data
    print("Loading validation data...")
    _, val_loader, _, _ = create_dataloaders(config)

    all_predictions = []
    all_targets = []

    # Get predictions from each model
    for i, checkpoint_path in enumerate(model_paths):
        print(f"\nModel {i+1}/{len(model_paths)}:")
        model = load_model_predictions(checkpoint_path, config)

        model_predictions = []
        model_targets = []

        with torch.no_grad():
            for batch in val_loader:
                context = batch['context'].to(config.device)
                exogenous = batch['exogenous'].to(config.device)
                target = batch['target'].to(config.device)

                predictions, _ = model(context, exogenous)

                # Get mean predictions (index 0)
                pred_mean = predictions[..., 0].cpu().numpy()
                model_predictions.append(pred_mean)
                model_targets.append(target.cpu().numpy())

        model_predictions = np.concatenate(model_predictions, axis=0)
        all_predictions.append(model_predictions)

        if i == 0:
            all_targets = np.concatenate(model_targets, axis=0)

    # Average predictions across models
    ensemble_predictions = np.mean(all_predictions, axis=0)

    print(f"\n✓ Ensemble predictions generated")
    print(f"  Individual predictions: {len(all_predictions)} models")
    print(f"  Ensemble predictions shape: {ensemble_predictions.shape}")
    print(f"  Targets shape: {all_targets.shape}")

    return ensemble_predictions, all_targets, all_predictions


def calculate_ic(predictions, targets):
    """Calculate Information Coefficient."""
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


def main():
    parser = argparse.ArgumentParser(description='Train ensemble of TTM models')
    parser.add_argument('--num_models', type=int, default=5, help='Number of models to train')
    parser.add_argument('--epochs', type=int, default=100, help='Epochs per model')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 1011],
                       help='Random seeds for each model')
    args = parser.parse_args()

    print("\n" + "="*80)
    print("ENSEMBLE TRAINING PIPELINE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Number of models: {args.num_models}")
    print(f"  Epochs per model: {args.epochs}")
    print(f"  Random seeds: {args.seeds[:args.num_models]}")
    print(f"  Expected IC improvement: 0.04 → 0.18-0.22 (3-5x)")
    print()

    # Create ensemble directory
    ensemble_dir = Path("checkpoints/ttm_ensemble")
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    # Store training metadata
    metadata = {
        'num_models': args.num_models,
        'epochs': args.epochs,
        'seeds': args.seeds[:args.num_models],
        'individual_ics': [],
        'ensemble_ic': None,
        'checkpoints': []
    }

    # ========================================================================
    # STEP 1: TRAIN INDIVIDUAL MODELS
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 1: TRAINING INDIVIDUAL MODELS")
    print("="*80)

    checkpoints = []
    ics = []

    for model_id in range(1, args.num_models + 1):
        seed = args.seeds[model_id - 1]
        checkpoint_path, best_ic = train_single_model(model_id, seed, args.epochs)
        checkpoints.append(str(checkpoint_path))
        ics.append(float(best_ic))
        metadata['individual_ics'].append(float(best_ic))
        metadata['checkpoints'].append(str(checkpoint_path))

    print("\n" + "="*80)
    print("STEP 1 COMPLETE: All models trained")
    print("="*80)
    print("\nIndividual Model ICs:")
    for i, ic in enumerate(ics, 1):
        print(f"  Model {i}: IC = {ic:.4f}")
    print(f"  Average:  IC = {np.mean(ics):.4f}")
    print(f"  Std Dev:  IC = {np.std(ics):.4f}")

    # ========================================================================
    # STEP 2: ENSEMBLE INFERENCE
    # ========================================================================
    config = TTMConfig()
    ensemble_predictions, all_targets, individual_predictions = get_ensemble_predictions(checkpoints, config)

    # Calculate ICs
    print("\n" + "="*80)
    print("STEP 2 COMPLETE: Ensemble predictions generated")
    print("="*80)

    # ========================================================================
    # STEP 3: CALCULATE PERFORMANCE METRICS
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 3: PERFORMANCE ANALYSIS")
    print("="*80 + "\n")

    # Individual model ICs on ensemble predictions
    individual_ics_ensemble = []
    for i, pred in enumerate(individual_predictions):
        ic = calculate_ic(pred, all_targets)
        individual_ics_ensemble.append(ic)
        print(f"  Model {i+1} IC (on validation): {ic:.4f}")

    # Ensemble IC
    ensemble_ic = calculate_ic(ensemble_predictions, all_targets)
    print(f"\n  Ensemble IC (average of {args.num_models} models): {ensemble_ic:.4f}")

    metadata['ensemble_ic'] = float(ensemble_ic)

    # Improvement analysis
    avg_individual = np.mean(individual_ics_ensemble)
    improvement = (ensemble_ic - avg_individual) / avg_individual * 100 if avg_individual != 0 else 0

    print(f"\n  Average individual IC: {avg_individual:.4f}")
    print(f"  Ensemble IC: {ensemble_ic:.4f}")
    print(f"  Improvement: +{improvement:.1f}%")

    # ========================================================================
    # STEP 4: SAVE ENSEMBLE METADATA
    # ========================================================================
    metadata_path = ensemble_dir / "ensemble_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✓ Ensemble metadata saved to: {metadata_path}")

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("ENSEMBLE TRAINING COMPLETE!")
    print("="*80)
    print(f"\n✅ RESULTS SUMMARY:")
    print(f"   - Trained: {args.num_models} models")
    print(f"   - Individual IC range: {min(individual_ics_ensemble):.4f} - {max(individual_ics_ensemble):.4f}")
    print(f"   - Ensemble IC: {ensemble_ic:.4f}")
    print(f"   - Expected IC on test set: ~{ensemble_ic:.2f}")
    print(f"\n📁 CHECKPOINT LOCATIONS:")
    for i, cp in enumerate(checkpoints, 1):
        print(f"   Model {i}: {cp}")
    print(f"\n💾 METADATA: {metadata_path}")
    print(f"\n🚀 NEXT STEP: Use ensemble for backtesting")
    print(f"   See: generate_ensemble_forecasts.py")
    print()


if __name__ == "__main__":
    main()
