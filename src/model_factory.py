"""
Factory for creating models from configuration.
"""
from typing import Dict, Any, List
import torch
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso

from mlp_family import (
    SimpleRegressor,
    ResidualRegressor,
    PyramidRegressor,
    AttentionResidualRegressor,
    RegularizedResidualRegressor,
    BatchNormResidualRegressor
)
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper


# Registry of PyTorch model classes
PYTORCH_MODEL_REGISTRY = {
    'SimpleRegressor': SimpleRegressor,
    'ResidualRegressor': ResidualRegressor,
    'PyramidRegressor': PyramidRegressor,
    'AttentionResidualRegressor': AttentionResidualRegressor,
    'RegularizedResidualRegressor': RegularizedResidualRegressor,
    'BatchNormResidualRegressor': BatchNormResidualRegressor,
}

# Registry of sklearn model classes
SKLEARN_MODEL_REGISTRY = {
    'RandomForestRegressor': RandomForestRegressor,
    'GradientBoostingRegressor': GradientBoostingRegressor,
    'Ridge': Ridge,
    'Lasso': Lasso,
}


class ModelFactory:
    """Factory for creating models from configuration dictionaries."""

    def __init__(self, input_dim: int, device: str = 'cpu'):
        """
        Initialize the model factory.

        Args:
            input_dim: Input feature dimension
            device: Device to use for PyTorch models ('cpu' or 'cuda')
        """
        self.input_dim = input_dim
        self.device = device

    def create_pytorch_model(self, config: Dict[str, Any], default_training: Dict[str, Any] = None) -> PyTorchModelWrapper:
        """
        Create a PyTorch model from configuration.

        Args:
            config: Model configuration dictionary with keys:
                - name: Model name
                - type: Model type (must be in PYTORCH_MODEL_REGISTRY)
                - params: Model parameters (hidden_dim, n_blocks, etc.)
                - training: Training parameters (lr, batch_size, epochs, etc.)
            default_training: Default training parameters to use if not specified in config

        Returns:
            PyTorchModelWrapper instance
        """
        name = config['name']
        model_type = config['type']
        model_params = config.get('params', {})
        training_params = config.get('training', {})

        # Merge with default training parameters
        if default_training:
            training_params = {**default_training, **training_params}

        # Get model class
        if model_type not in PYTORCH_MODEL_REGISTRY:
            raise ValueError(f"Unknown PyTorch model type: {model_type}. "
                           f"Available types: {list(PYTORCH_MODEL_REGISTRY.keys())}")

        model_class = PYTORCH_MODEL_REGISTRY[model_type]

        # Create model instance with input_dim
        model_instance = model_class(input_dim=self.input_dim, **model_params)

        # Extract training parameters
        lr = training_params.get('lr', 0.001)
        batch_size = training_params.get('batch_size', 256)
        epochs = training_params.get('epochs', 100)
        early_stopping_patience = training_params.get('early_stopping_patience', None)
        weight_decay = training_params.get('weight_decay', 0.0)
        verbose = training_params.get('verbose', True)

        # Create wrapper
        wrapper = PyTorchModelWrapper(
            name=name,
            model=model_instance,
            lr=lr,
            batch_size=batch_size,
            epochs=epochs,
            device=self.device,
            verbose=verbose,
            early_stopping_patience=early_stopping_patience,
            weight_decay=weight_decay
        )

        return wrapper

    def create_sklearn_model(self, config: Dict[str, Any]) -> SklearnModelWrapper:
        """
        Create a scikit-learn model from configuration.

        Args:
            config: Model configuration dictionary with keys:
                - name: Model name
                - type: Model type (must be in SKLEARN_MODEL_REGISTRY)
                - params: Model parameters

        Returns:
            SklearnModelWrapper instance
        """
        name = config['name']
        model_type = config['type']
        model_params = config.get('params', {})

        # Get model class
        if model_type not in SKLEARN_MODEL_REGISTRY:
            raise ValueError(f"Unknown sklearn model type: {model_type}. "
                           f"Available types: {list(SKLEARN_MODEL_REGISTRY.keys())}")

        model_class = SKLEARN_MODEL_REGISTRY[model_type]

        # Create wrapper
        wrapper = SklearnModelWrapper(
            name=name,
            model=model_class,
            **model_params
        )

        return wrapper

    def create_models_from_config(self,
                                  pytorch_configs: List[Dict[str, Any]] = None,
                                  sklearn_configs: List[Dict[str, Any]] = None,
                                  default_training: Dict[str, Any] = None) -> List:
        """
        Create multiple models from configuration lists.

        Args:
            pytorch_configs: List of PyTorch model configurations
            sklearn_configs: List of sklearn model configurations
            default_training: Default training parameters for PyTorch models

        Returns:
            List of model wrappers
        """
        models = []

        # Create PyTorch models
        if pytorch_configs:
            for config in pytorch_configs:
                try:
                    model = self.create_pytorch_model(config, default_training)
                    models.append(model)
                except Exception as e:
                    print(f"Warning: Failed to create PyTorch model {config.get('name', 'unknown')}: {e}")

        # Create sklearn models
        if sklearn_configs:
            for config in sklearn_configs:
                try:
                    model = self.create_sklearn_model(config)
                    models.append(model)
                except Exception as e:
                    print(f"Warning: Failed to create sklearn model {config.get('name', 'unknown')}: {e}")

        return models
