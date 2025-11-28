"""
Demonstration: How to create and run your own custom experiments.

This script shows you how to:
1. Create the experiment manager
2. Add individual models
3. Compare specific models
4. Access and use the results
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from mlp_family import SimpleRegressor, ResidualRegressor
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper
from experiment_manager import ExperimentManager


def main():
    print("="*80)
    print("CUSTOM EXPERIMENT DEMONSTRATION")
    print("="*80)
    print("\nThis demo shows how to create your own experiments\n")

    # ========================================================================
    # Step 1: Initialize the Experiment Manager
    # ========================================================================
    print("Step 1: Initialize Experiment Manager")
    print("-" * 80)

    exp_manager = ExperimentManager(
        data_path='data/task3_train.csv',
        test_size=0.2,          # 20% validation set
        random_state=42,         # For reproducibility
        results_dir='results'
    )

    # Get data info
    X_train, X_val, y_train, y_val = exp_manager.get_data_splits()
    input_dim = X_train.shape[1]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"✓ Data loaded and split")
    print(f"  Input features: {input_dim}")
    print(f"  Device: {device}\n")

    # ========================================================================
    # Step 2: Create and Compare PyTorch Models (with vs without ResBlocks)
    # ========================================================================
    print("Step 2: Compare PyTorch Models (Simple vs Residual)")
    print("-" * 80)

    # Model WITHOUT ResBlocks
    simple_model = PyTorchModelWrapper(
        name='Simple_MLP',
        model=SimpleRegressor(input_dim=input_dim, hidden_dim=64),
        lr=0.001,
        batch_size=32,
        epochs=50,  # Using fewer epochs for demo
        device=device,
        verbose=True,  # Show training progress
        early_stopping_patience=10
    )

    # Model WITH ResBlocks
    residual_model = PyTorchModelWrapper(
        name='Residual_MLP',
        model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=2),
        lr=0.001,
        batch_size=32,
        epochs=50,
        device=device,
        verbose=True,
        early_stopping_patience=10
    )

    # Run both experiments
    exp_manager.run_experiment(simple_model)
    exp_manager.run_experiment(residual_model)

    print("\n" + "="*80)
    print("PYTORCH MODELS COMPARISON")
    print("="*80)
    exp_manager.compare_results(metric='val_rmse')

    # ========================================================================
    # Step 3: Add Scikit-learn Models
    # ========================================================================
    print("\nStep 3: Add Scikit-learn Models")
    print("-" * 80)

    # Random Forest
    rf_model = SklearnModelWrapper(
        name='RandomForest',
        model=RandomForestRegressor,
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    # Decision Tree
    dt_model = SklearnModelWrapper(
        name='DecisionTree',
        model=DecisionTreeRegressor,
        max_depth=10,
        random_state=42
    )

    # Run experiments
    exp_manager.run_experiment(rf_model)
    exp_manager.run_experiment(dt_model)

    # ========================================================================
    # Step 4: Compare ALL Models
    # ========================================================================
    print("\n" + "="*80)
    print("ALL MODELS COMPARISON")
    print("="*80)

    df = exp_manager.compare_results(metric='val_rmse', ascending=True)

    # ========================================================================
    # Step 5: Access Results Programmatically
    # ========================================================================
    print("\nStep 5: Access Results Programmatically")
    print("-" * 80)

    # Get best model
    best = exp_manager.get_best_model_result(metric='val_rmse', minimize=True)
    print(f"\nBest model by Val RMSE: {best['experiment_name']}")
    print(f"  RMSE: {best['metrics']['val_rmse']:.4f}")
    print(f"  R²: {best['metrics']['val_r2']:.4f}")

    # Access all results
    print(f"\nTotal experiments run: {len(exp_manager.results)}")
    print("\nAll experiment names:")
    for i, result in enumerate(exp_manager.results, 1):
        print(f"  {i}. {result['experiment_name']}")
        print(f"     - Val RMSE: {result['metrics']['val_rmse']:.4f}")
        print(f"     - Val R²: {result['metrics']['val_r2']:.4f}")

    # ========================================================================
    # Step 6: Save Results
    # ========================================================================
    print("\n" + "="*80)
    print("Step 6: Save Results")
    print("="*80)

    exp_manager.save_results(filename='demo_results.json')
    print("✓ Results saved to results/demo_results.json")

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("""
This demo showed you how to:

1. Initialize ExperimentManager with your data
2. Wrap PyTorch models (SimpleRegressor, ResidualRegressor)
3. Wrap scikit-learn models (RandomForest, DecisionTree)
4. Run experiments with consistent train/val splits
5. Compare results across all models
6. Access results programmatically
7. Save results to JSON

To create your own experiments:
- Define your models in src/mlp_family.py (PyTorch) or use any sklearn model
- Wrap them with PyTorchModelWrapper or SklearnModelWrapper
- Run with exp_manager.run_experiment(model)
- Compare and analyze results!
    """)


if __name__ == '__main__':
    main()
