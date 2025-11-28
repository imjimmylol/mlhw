"""
Convenience script to run model comparison experiments from the root directory.

Usage:
    python run_comparison.py                    # Run all models
    python run_comparison.py --quick            # Run quick comparison (fewer models)
    python run_comparison.py --pytorch-only     # Only PyTorch models
    python run_comparison.py --sklearn-only     # Only scikit-learn models
"""
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso

from mlp_family import SimpleRegressor, ResidualRegressor, PyramidRegressor, AttentionResidualRegressor, RegularizedResidualRegressor, BatchNormResidualRegressor
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper
from experiment_manager import ExperimentManager


def create_pytorch_models(input_dim, device, early_stopping_patience=10, batch_size=256):
    """Create PyTorch models for comparison.

    Args:
        input_dim: Input feature dimension
        device: Device to train on ('cpu' or 'cuda')
        early_stopping_patience: Number of epochs to wait for improvement before stopping (default: 10)
        batch_size: Batch size for training (default: 256)
    """
    models = []

    # Simple MLP (small)
    models.append(
        PyTorchModelWrapper(
            name='SimpleRegressor_64',
            model=SimpleRegressor(input_dim=input_dim, hidden_dim=64),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Simple MLP (large)
    models.append(
        PyTorchModelWrapper(
            name='SimpleRegressor_128',
            model=SimpleRegressor(input_dim=input_dim, hidden_dim=128),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Residual Network (2 blocks)
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_2blocks_hidden32',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=2),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_2blocks_hidden16',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=16, n_blocks=2),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )
    # Residual Network (2 blocks)
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_2blocks_hidden64',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=2),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Residual Network (4 blocks)
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_4blocks_hidden64',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_4blocks_hidden32',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Residual Network (large)
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_128',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=128, n_blocks=2),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Pyramid Regressor (progressive narrowing: 128 -> 64 -> 32 -> 16)
    models.append(
        PyTorchModelWrapper(
            name='PyramidRegressor_128',
            model=PyramidRegressor(input_dim=input_dim, base_dim=128),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Pyramid Regressor (smaller: 64 -> 32 -> 16 -> 8)
    models.append(
        PyTorchModelWrapper(
            name='PyramidRegressor_64',
            model=PyramidRegressor(input_dim=input_dim, base_dim=64),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )
    models.append(
        PyTorchModelWrapper(
            name='PyramidRegressor_32',
            model=PyramidRegressor(input_dim=input_dim, base_dim=32),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )
    # Attention Residual Regressor (hidden_dim=32, 4 blocks)
    models.append(
        PyTorchModelWrapper(
            name='AttentionResidualRegressor_32',
            model=AttentionResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Attention Residual Regressor (hidden_dim=64, 4 blocks)
    models.append(
        PyTorchModelWrapper(
            name='AttentionResidualRegressor_64',
            model=AttentionResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # Regularized Residual Regressor (dropout=0.3, L2=1e-4)
    models.append(
        PyTorchModelWrapper(
            name='RegularizedResidualRegressor_dropout0.3',
            model=RegularizedResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4, dropout=0.3),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    # Regularized Residual Regressor (dropout=0.4, L2=1e-4)
    models.append(
        PyTorchModelWrapper(
            name='RegularizedResidualRegressor_dropout0.4',
            model=RegularizedResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4, dropout=0.4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    # Regularized Residual Regressor (dropout=0.5, L2=1e-4)
    models.append(
        PyTorchModelWrapper(
            name='RegularizedResidualRegressor_dropout0.5',
            model=RegularizedResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4, dropout=0.5),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    # Regularized Residual Regressor (hidden_dim=64, dropout=0.3, L2=1e-4)
    models.append(
        PyTorchModelWrapper(
            name='RegularizedResidualRegressor_h64_dropout0.3',
            model=RegularizedResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4, dropout=0.3),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    # BatchNorm Residual Regressor (hidden_dim=32, no dropout, no L2)
    models.append(
        PyTorchModelWrapper(
            name='BatchNormResidualRegressor_32',
            model=BatchNormResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # BatchNorm Residual Regressor (hidden_dim=32, no dropout, with L2)
    models.append(
        PyTorchModelWrapper(
            name='BatchNormResidualRegressor_32_L2',
            model=BatchNormResidualRegressor(input_dim=input_dim, hidden_dim=32, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    # BatchNorm Residual Regressor (hidden_dim=64, no dropout, no L2)
    models.append(
        PyTorchModelWrapper(
            name='BatchNormResidualRegressor_64',
            model=BatchNormResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience
        )
    )

    # BatchNorm Residual Regressor (hidden_dim=64, no dropout, with L2)
    models.append(
        PyTorchModelWrapper(
            name='BatchNormResidualRegressor_64_L2',
            model=BatchNormResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4),
            lr=0.001,
            batch_size=batch_size,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=early_stopping_patience,
            weight_decay=1e-4
        )
    )

    return models


def create_sklearn_models():
    """Create scikit-learn models for comparison."""
    models = []

    # Random Forest (100 trees)
    models.append(
        SklearnModelWrapper(
            name='RandomForest_100',
            model=RandomForestRegressor,
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    )

    # Random Forest (200 trees)
    models.append(
        SklearnModelWrapper(
            name='RandomForest_200',
            model=RandomForestRegressor,
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        )
    )

    # Gradient Boosting
    models.append(
        SklearnModelWrapper(
            name='GradientBoosting',
            model=GradientBoostingRegressor,
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
    )

    # Ridge Regression
    models.append(
        SklearnModelWrapper(
            name='Ridge',
            model=Ridge,
            alpha=1.0,
            random_state=42
        )
    )

    # Lasso Regression
    models.append(
        SklearnModelWrapper(
            name='Lasso',
            model=Lasso,
            alpha=1.0,
            random_state=42
        )
    )

    return models


def main():
    parser = argparse.ArgumentParser(description='Compare different ML models')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick comparison with fewer models')
    parser.add_argument('--pytorch-only', action='store_true',
                        help='Only run PyTorch models')
    parser.add_argument('--sklearn-only', action='store_true',
                        help='Only run scikit-learn models')
    parser.add_argument('--data-path', type=str, default='data/task3_train.csv',
                        help='Path to training data')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Validation set size (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--early-stopping-patience', type=int, default=1,
                        help='Early stopping patience for PyTorch models (default: 10)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for PyTorch models (default: 256)')

    args = parser.parse_args()

    # Initialize experiment manager
    print("="*80)
    print("MODEL COMPARISON EXPERIMENT")
    print("="*80)

    exp_manager = ExperimentManager(
        data_path=args.data_path,
        test_size=args.test_size,
        random_state=args.random_state,
        results_dir='results'
    )

    # Get input dimension
    X_train, X_val, y_train, y_val = exp_manager.get_data_splits()
    input_dim = X_train.shape[1]

    # Detect device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # Collect models
    models = []

    if not args.sklearn_only:
        pytorch_models = create_pytorch_models(input_dim, device, args.early_stopping_patience, args.batch_size)
        if args.quick:
            # Only use 2 PyTorch models for quick test
            models.extend(pytorch_models[:2])
        else:
            models.extend(pytorch_models)
        print(f"Added {len(pytorch_models) if not args.quick else 2} PyTorch models")
        print(f"Early stopping patience: {args.early_stopping_patience} epochs")
        print(f"Batch size: {args.batch_size}")

    if not args.pytorch_only:
        sklearn_models = create_sklearn_models()
        if args.quick:
            # Only use 2 sklearn models for quick test
            models.extend(sklearn_models[:2])
        else:
            models.extend(sklearn_models)
        print(f"Added {len(sklearn_models) if not args.quick else 2} scikit-learn models")

    print(f"\nTotal models to evaluate: {len(models)}\n")

    # Run experiments
    exp_manager.run_multiple_experiments(models)

    # Compare results
    print("\n" + "="*80)
    print("RESULTS COMPARISON")
    print("="*80)

    df = exp_manager.compare_results(metric='val_rmse', ascending=True)

    # Show best model
    best_result = exp_manager.get_best_model_result(metric='val_rmse', minimize=True)
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    print(f"Model: {best_result['experiment_name']}")
    print(f"Val RMSE: {best_result['metrics']['val_rmse']:.4f}")
    print(f"Val R²: {best_result['metrics']['val_r2']:.4f}")
    print(f"Training time: {best_result['training_time']:.2f}s")
    print()

    # Save results
    exp_manager.save_results()


if __name__ == '__main__':
    main()
