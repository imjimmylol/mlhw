"""
Experiment manager for running and comparing multiple models consistently.
"""
import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from model_wrappers import BaseModelWrapper


class ExperimentManager:
    """Manages experiments with consistent data splits and evaluation."""

    def __init__(self,
                 data_path: str,
                 test_size: float = 0.2,
                 random_state: int = 42,
                 results_dir: str = 'results'):
        """
        Initialize experiment manager.

        Args:
            data_path: Path to training data CSV
            test_size: Fraction of data to use for validation
            random_state: Random seed for reproducibility
            results_dir: Directory to save results
        """
        self.data_path = data_path
        self.test_size = test_size
        self.random_state = random_state
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)

        # Load and split data once
        self._load_and_split_data()

        # Store experiment results
        self.results = []

    def _load_and_split_data(self):
        """Load data and create train/validation split."""
        # Load data
        df = pd.read_csv(self.data_path)

        # Separate features and target
        X = df.drop('value', axis=1).values
        y = df['value'].values

        # Split data
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state
        )

        print(f"Data loaded: {len(X)} samples")
        print(f"Train set: {len(self.X_train)} samples")
        print(f"Validation set: {len(self.X_val)} samples")
        print(f"Features: {X.shape[1]}")

    def get_data_splits(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the consistent train/validation splits.

        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        return self.X_train, self.X_val, self.y_train, self.y_val

    def run_experiment(self, model: BaseModelWrapper, experiment_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Run an experiment with a model.

        Args:
            model: Model wrapper to train and evaluate
            experiment_name: Optional name for this experiment (defaults to model.name)

        Returns:
            Dictionary with experiment results
        """
        if experiment_name is None:
            experiment_name = model.name

        print(f"\n{'='*60}")
        print(f"Running experiment: {experiment_name}")
        print(f"{'='*60}")

        # Start timer
        start_time = time.time()

        # Train model
        print("\nTraining model...")
        history = model.fit(self.X_train, self.y_train, self.X_val, self.y_val)

        # Make predictions
        train_pred = model.predict(self.X_train)
        val_pred = model.predict(self.X_val)

        # Calculate metrics
        metrics = {
            'train_mse': mean_squared_error(self.y_train, train_pred),
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
            'train_mae': mean_absolute_error(self.y_train, train_pred),
            'train_r2': r2_score(self.y_train, train_pred),
            'val_mse': mean_squared_error(self.y_val, val_pred),
            'val_rmse': np.sqrt(mean_squared_error(self.y_val, val_pred)),
            'val_mae': mean_absolute_error(self.y_val, val_pred),
            'val_r2': r2_score(self.y_val, val_pred),
        }

        # Training time
        training_time = time.time() - start_time

        # Store results
        result = {
            'experiment_name': experiment_name,
            'model_name': model.name,
            'model_params': model.get_params(),
            'metrics': metrics,
            'training_time': training_time,
            'history': history
        }

        self.results.append(result)

        # Print results
        print(f"\nResults for {experiment_name}:")
        print(f"  Training time: {training_time:.2f}s")
        print(f"  Train RMSE: {metrics['train_rmse']:.4f}")
        print(f"  Val RMSE: {metrics['val_rmse']:.4f}")
        print(f"  Train R²: {metrics['train_r2']:.4f}")
        print(f"  Val R²: {metrics['val_r2']:.4f}")

        return result

    def run_multiple_experiments(self, models: List[BaseModelWrapper]) -> List[Dict[str, Any]]:
        """
        Run experiments with multiple models.

        Args:
            models: List of model wrappers to evaluate

        Returns:
            List of experiment results
        """
        results = []
        for model in models:
            result = self.run_experiment(model)
            results.append(result)

        return results

    def compare_results(self, metric: str = 'val_rmse', ascending: bool = True):
        """
        Compare results across all experiments.

        Args:
            metric: Metric to sort by (default: 'val_rmse')
            ascending: Sort order (True for lower is better)
        """
        if not self.results:
            print("No experiments have been run yet!")
            return

        print(f"\n{'='*80}")
        print(f"COMPARISON OF ALL EXPERIMENTS (sorted by {metric})")
        print(f"{'='*80}\n")

        # Create comparison DataFrame
        comparison_data = []
        for result in self.results:
            row = {
                'Experiment': result['experiment_name'],
                'Model': result['model_name'],
                'Train RMSE': result['metrics']['train_rmse'],
                'Val RMSE': result['metrics']['val_rmse'],
                'Train R²': result['metrics']['train_r2'],
                'Val R²': result['metrics']['val_r2'],
                'Train MAE': result['metrics']['train_mae'],
                'Val MAE': result['metrics']['val_mae'],
                'Time (s)': result['training_time']
            }
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)

        # Sort by specified metric
        metric_col_map = {
            'val_rmse': 'Val RMSE',
            'train_rmse': 'Train RMSE',
            'val_r2': 'Val R²',
            'train_r2': 'Train R²',
            'val_mae': 'Val MAE',
            'train_mae': 'Train MAE'
        }

        if metric in metric_col_map:
            sort_col = metric_col_map[metric]
            df = df.sort_values(sort_col, ascending=ascending)

        print(df.to_string(index=False))
        print(f"\n{'='*80}\n")

        return df

    def save_results(self, filename: Optional[str] = None):
        """
        Save all experiment results to JSON file.

        Args:
            filename: Optional filename (defaults to timestamp)
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"experiment_results_{timestamp}.json"

        filepath = self.results_dir / filename

        # Prepare results for JSON serialization
        serializable_results = []
        for result in self.results:
            serializable_result = result.copy()
            # Convert numpy arrays to lists if present in history
            if 'history' in serializable_result:
                history = serializable_result['history']
                for key, value in history.items():
                    if isinstance(value, np.ndarray):
                        history[key] = value.tolist()
                    elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.ndarray):
                        history[key] = [v.tolist() for v in value]
            serializable_results.append(serializable_result)

        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Results saved to: {filepath}")

    def get_best_model_result(self, metric: str = 'val_rmse', minimize: bool = True) -> Dict[str, Any]:
        """
        Get the best performing model result.

        Args:
            metric: Metric to compare (default: 'val_rmse')
            minimize: Whether lower is better (default: True)

        Returns:
            Best model result dictionary
        """
        if not self.results:
            raise ValueError("No experiments have been run yet!")

        best_result = None
        best_value = float('inf') if minimize else float('-inf')

        for result in self.results:
            value = result['metrics'][metric]
            if minimize:
                if value < best_value:
                    best_value = value
                    best_result = result
            else:
                if value > best_value:
                    best_value = value
                    best_result = result

        return best_result
