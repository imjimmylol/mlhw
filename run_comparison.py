"""
Convenience script to run model comparison experiments from configuration files.

Usage:
    python run_comparison.py                              # Use default config
    python run_comparison.py --config configs/quick.yaml  # Use specific config
    python run_comparison.py --quick                      # Use quick config
    python run_comparison.py --pytorch-only               # Use pytorch-only config
    python run_comparison.py --sklearn-only               # Use sklearn-only config
"""
import sys
import argparse
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
from model_factory import ModelFactory
from experiment_manager import ExperimentManager


def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Compare different ML models using configuration files')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file (default: configs/default.yaml)')
    parser.add_argument('--quick', action='store_true',
                        help='Use quick config (configs/quick.yaml)')
    parser.add_argument('--pytorch-only', action='store_true',
                        help='Use pytorch-only config (configs/pytorch_only.yaml)')
    parser.add_argument('--sklearn-only', action='store_true',
                        help='Use sklearn-only config (configs/sklearn_only.yaml)')

    # Override options
    parser.add_argument('--data-path', type=str, default=None,
                        help='Override data path from config')
    parser.add_argument('--test-size', type=float, default=None,
                        help='Override validation set size from config')
    parser.add_argument('--random-state', type=int, default=None,
                        help='Override random seed from config')
    parser.add_argument('--early-stopping-patience', type=int, default=None,
                        help='Override early stopping patience for PyTorch models')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size for PyTorch models')

    args = parser.parse_args()

    # Determine config file
    if args.config:
        config_path = args.config
    elif args.quick:
        config_path = 'configs/quick.yaml'
    elif args.pytorch_only:
        config_path = 'configs/pytorch_only.yaml'
    elif args.sklearn_only:
        config_path = 'configs/sklearn_only.yaml'
    else:
        config_path = 'configs/default.yaml'

    # Load configuration
    print("=" * 80)
    print("MODEL COMPARISON EXPERIMENT")
    print("=" * 80)
    print(f"Loading configuration from: {config_path}")

    try:
        config = load_config(config_path)
    except FileNotFoundError:
        print(f"Error: Configuration file not found: {config_path}")
        print("Available configs:")
        print("  - configs/default.yaml")
        print("  - configs/quick.yaml")
        print("  - configs/pytorch_only.yaml")
        print("  - configs/sklearn_only.yaml")
        return

    # Extract experiment settings
    exp_config = config.get('experiment', {})
    data_path = args.data_path or exp_config.get('data_path', 'data/task3_train.csv')
    test_size = args.test_size or exp_config.get('test_size', 0.2)
    random_state = args.random_state or exp_config.get('random_state', 42)
    results_dir = exp_config.get('results_dir', 'results')

    # Extract training settings
    training_config = config.get('training', {})
    if args.early_stopping_patience is not None:
        training_config['early_stopping_patience'] = args.early_stopping_patience
    if args.batch_size is not None:
        training_config['batch_size'] = args.batch_size

    # Initialize experiment manager
    exp_manager = ExperimentManager(
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
        results_dir=results_dir
    )

    # Get input dimension
    X_train, X_val, y_train, y_val = exp_manager.get_data_splits()
    input_dim = X_train.shape[1]

    # Detect device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Input dimension: {input_dim}")
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}\n")

    # Create model factory
    factory = ModelFactory(input_dim=input_dim, device=device)

    # Get model configurations
    pytorch_configs = config.get('pytorch_models', [])
    sklearn_configs = config.get('sklearn_models', [])

    print(f"PyTorch models to train: {len(pytorch_configs)}")
    print(f"Sklearn models to train: {len(sklearn_configs)}")

    if pytorch_configs and training_config:
        print(f"\nPyTorch training settings:")
        for key, value in training_config.items():
            print(f"  {key}: {value}")

    # Create models from configuration
    models = factory.create_models_from_config(
        pytorch_configs=pytorch_configs,
        sklearn_configs=sklearn_configs,
        default_training=training_config
    )

    print(f"\nTotal models to evaluate: {len(models)}\n")

    if len(models) == 0:
        print("No models to train. Check your configuration file.")
        return

    # Run experiments
    exp_manager.run_multiple_experiments(models)

    # Compare results
    print("\n" + "=" * 80)
    print("RESULTS COMPARISON")
    print("=" * 80)

    df = exp_manager.compare_results(metric='val_rmse', ascending=True)

    # Show best model
    best_result = exp_manager.get_best_model_result(metric='val_rmse', minimize=True)
    print("\n" + "=" * 80)
    print("BEST MODEL")
    print("=" * 80)
    print(f"Model: {best_result['experiment_name']}")
    print(f"Val RMSE: {best_result['metrics']['val_rmse']:.4f}")
    print(f"Val R²: {best_result['metrics']['val_r2']:.4f}")
    print(f"Training time: {best_result['training_time']:.2f}s")
    print()

    # Save results
    exp_manager.save_results()


if __name__ == '__main__':
    main()
