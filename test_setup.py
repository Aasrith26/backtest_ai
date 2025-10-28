# test_setup.py - Test the updated configuration and model
"""
Quick validation test for TTM setup.
Run this before full training to verify everything works.
"""
from portfolio_enhancer.ttm_forecaster.config import TTMConfig, print_config
from portfolio_enhancer.ttm_forecaster.ttm_model import create_ttm_model
import torch

def test_config():
    """Test configuration."""
    print("\n" + "="*80)
    print("TEST 1: Configuration")
    print("="*80)

    try:
        config = TTMConfig()
        print_config(config)
        print("✓ Configuration loaded successfully")
        return config
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_creation(config):
    """Test model creation."""
    print("\n" + "="*80)
    print("TEST 2: Model Creation")
    print("="*80)

    try:
        model = create_ttm_model(config)
        print("\n✓ Model created successfully")
        return model
    except Exception as e:
        print(f"❌ Model creation test failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_forward_pass(model, config):
    """Test forward pass."""
    print("\n" + "="*80)
    print("TEST 3: Forward Pass")
    print("="*80)

    try:
        batch_size = 16
        context = torch.randn(batch_size, 128, 4)      # Note: 128 context length now
        exogenous = torch.randn(batch_size, 128, 13)   # Note: 13 features now

        print(f"\n  Input shapes:")
        print(f"    Context:   {context.shape} (batch, context=128, assets=4)")
        print(f"    Exogenous: {exogenous.shape} (batch, context=128, features=13)")

        predictions, regimes = model(context, exogenous)

        print(f"\n  Output shapes:")
        print(f"    Predictions: {predictions.shape} (expected: [16, 4, 5])")
        print(f"    Regimes:     {regimes.shape} (expected: [16, 3])")

        # Validate shapes
        assert predictions.shape == (batch_size, 4, 5), f"Wrong predictions shape: {predictions.shape}"
        assert regimes.shape == (batch_size, 3), f"Wrong regimes shape: {regimes.shape}"

        print("\n✓ Forward pass successful!")
        print("  All shapes correct")
        return True
    except Exception as e:
        print(f"❌ Forward pass test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_features():
    """Test that data has required features."""
    print("\n" + "="*80)
    print("TEST 4: Data Features")
    print("="*80)

    try:
        import pandas as pd
        from portfolio_enhancer.ttm_forecaster.config import TTMConfig

        config = TTMConfig()

        print(f"\n  Loading: {config.data_path}")
        df = pd.read_csv(config.data_path)

        print(f"  Loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

        # Check for new features
        required_features = [
            'returns_5d', 'returns_21d', 'volatility_21d', 'volatility_ratio',
            'trend_strength', 'risk_adj_momentum', 'relative_strength'
        ]

        missing = [f for f in required_features if f not in df.columns]

        if missing:
            print(f"\n  ⚠️  Missing features: {missing}")
            print("\n  You need to run feature_engineering.py first!")
            print("  Run: python portfolio_enhancer/ttm_forecaster/feature_engineering.py")
            return False
        else:
            print("\n  ✓ All required features present")
            print(f"    Features found: {required_features}")
            return True

    except FileNotFoundError:
        print(f"\n  ❌ Data file not found: {config.data_path}")
        return False
    except Exception as e:
        print(f"❌ Data features test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("TTM SETUP VALIDATION")
    print("="*80)

    results = {}

    # Test 1: Config
    config = test_config()
    results['config'] = config is not None

    if not results['config']:
        print("\n❌ Cannot proceed without valid config")
        return

    # Test 2: Model
    model = test_model_creation(config)
    results['model'] = model is not None

    if not results['model']:
        print("\n❌ Cannot proceed without valid model")
        return

    # Test 3: Forward pass
    results['forward'] = test_forward_pass(model, config)

    # Test 4: Data features
    results['features'] = test_data_features()

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"  {test_name.upper():12s}: {status}")

    all_passed = all(results.values())

    print("="*80)
    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        print("   You're ready to start training")
        print("\n   Run: python ttm_train.py --mode full --epochs 100")
    else:
        print("\n⚠️  SOME TESTS FAILED")
        print("   Fix the issues above before training")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
