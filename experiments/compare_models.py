"""
Example script comparing different models on the same dataset.

This script demonstrates how to:
1. Compare PyTorch models (with/without ResBlocks)
2. Compare scikit-learn models (Random Forest, Gradient Boosting, etc.)
3. Use the same train/validation split for fair comparison
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import torch
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR

from mlp_family import SimpleRegressor, ResidualRegressor
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper
from experiment_manager import ExperimentManager


def main():
    # Initialize experiment manager
    data_path = Path(__file__).parent.parent / 'data' / 'task3_train.csv'
    exp_manager = ExperimentManager(
        data_path=str(data_path),
        test_size=0.2,
        random_state=42,
        results_dir=str(Path(__file__).parent.parent / 'results')
    )

    # Get input dimension from data
    X_train, X_val, y_train, y_val = exp_manager.get_data_splits()
    input_dim = X_train.shape[1]
    print(f"\nInput dimension: {input_dim}")

    # Detect device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # ========================================================================
    # Define models to compare
    # ========================================================================

    models = []

    # ------------------------------------------------------------------------
    # PyTorch Models
    # ------------------------------------------------------------------------

    # 1. Simple MLP (no residual blocks)
    models.append(
        PyTorchModelWrapper(
            name='SimpleRegressor_small',
            model=SimpleRegressor(input_dim=input_dim, hidden_dim=64),
            lr=0.001,
            batch_size=32,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=15
        )
    )

    # 2. Simple MLP with larger hidden dimension
    models.append(
        PyTorchModelWrapper(
            name='SimpleRegressor_large',
            model=SimpleRegressor(input_dim=input_dim, hidden_dim=128),
            lr=0.001,
            batch_size=32,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=15
        )
    )

    # 3. Residual Network with 2 blocks
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_2blocks',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=2),
            lr=0.001,
            batch_size=32,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=15
        )
    )

    # 4. Residual Network with 4 blocks
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_4blocks',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=4),
            lr=0.001,
            batch_size=32,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=15
        )
    )

    # 5. Residual Network with larger hidden dimension
    models.append(
        PyTorchModelWrapper(
            name='ResidualRegressor_large',
            model=ResidualRegressor(input_dim=input_dim, hidden_dim=128, n_blocks=2),
            lr=0.001,
            batch_size=32,
            epochs=100,
            device=device,
            verbose=False,
            early_stopping_patience=15
        )
    )

    # ------------------------------------------------------------------------
    # Scikit-learn Models
    # ------------------------------------------------------------------------

    # 6. Random Forest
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

    # 7. Random Forest with more trees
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

    # 8. Gradient Boosting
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

    # 9. Ridge Regression
    models.append(
        SklearnModelWrapper(
            name='Ridge',
            model=Ridge,
            alpha=1.0,
            random_state=42
        )
    )

    # 10. Lasso Regression
    models.append(
        SklearnModelWrapper(
            name='Lasso',
            model=Lasso,
            alpha=1.0,
            random_state=42
        )
    )

    # ========================================================================
    # Run all experiments
    # ========================================================================

    print(f"\nRunning {len(models)} experiments...\n")
    exp_manager.run_multiple_experiments(models)

    # ========================================================================
    # Compare results
    # ========================================================================

    print("\n" + "="*80)
    print("COMPARISON BY VALIDATION RMSE (lower is better)")
    print("="*80)
    exp_manager.compare_results(metric='val_rmse', ascending=True)

    print("\n" + "="*80)
    print("COMPARISON BY VALIDATION R² (higher is better)")
    print("="*80)
    exp_manager.compare_results(metric='val_r2', ascending=False)

    # ========================================================================
    # Get best model
    # ========================================================================

    best_result = exp_manager.get_best_model_result(metric='val_rmse', minimize=True)
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    print(f"Model: {best_result['experiment_name']}")
    print(f"Val RMSE: {best_result['metrics']['val_rmse']:.4f}")
    print(f"Val R²: {best_result['metrics']['val_r2']:.4f}")
    print(f"Training time: {best_result['training_time']:.2f}s")

    # ========================================================================
    # Save results
    # ========================================================================

    exp_manager.save_results()


if __name__ == '__main__':
    main()
