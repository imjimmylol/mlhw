"""
Model wrappers to provide a unified interface for different ML frameworks.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class BaseModelWrapper(ABC):
    """Base class for all model wrappers."""

    def __init__(self, name: str):
        self.name = name
        self.is_trained = False

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)

        Returns:
            Dictionary with training history/metrics
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input features

        Returns:
            Predictions
        """
        pass

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return model parameters/configuration."""
        pass


class PyTorchModelWrapper(BaseModelWrapper):
    """Wrapper for PyTorch models."""

    def __init__(self,
                 name: str,
                 model: nn.Module,
                 lr: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 100,
                 device: str = 'cpu',
                 verbose: bool = True,
                 early_stopping_patience: Optional[int] = None,
                 weight_decay: float = 0.0):
        """
        Initialize PyTorch model wrapper.

        Args:
            name: Model name for tracking
            model: PyTorch model instance
            lr: Learning rate
            batch_size: Batch size for training
            epochs: Number of training epochs
            device: Device to train on ('cpu' or 'cuda')
            verbose: Whether to print training progress
            early_stopping_patience: If set, stop training if validation loss doesn't improve for this many epochs
            weight_decay: L2 regularization weight decay (default: 0.0)
        """
        super().__init__(name)
        self.model = model.to(device)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device
        self.verbose = verbose
        self.early_stopping_patience = early_stopping_patience
        self.weight_decay = weight_decay
        self.history = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Train the PyTorch model."""
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).reshape(-1, 1).to(self.device)

        # Create DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        # Setup optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.MSELoss()

        # Training history
        train_losses = []
        val_losses = []

        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        # Create progress bar
        epoch_iterator = tqdm(range(self.epochs), desc=f"Training {self.name}", disable=not self.verbose)

        for epoch in epoch_iterator:
            # Training
            self.model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch_X.size(0)

            epoch_loss /= len(X_train)
            train_losses.append(epoch_loss)

            # Validation
            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    X_val_t = torch.FloatTensor(X_val).to(self.device)
                    y_val_t = torch.FloatTensor(y_val).reshape(-1, 1).to(self.device)
                    val_outputs = self.model(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()
                    val_losses.append(val_loss)

                # Update progress bar
                epoch_iterator.set_postfix({
                    'train_loss': f'{epoch_loss:.4f}',
                    'val_loss': f'{val_loss:.4f}',
                    'patience': f'{patience_counter}/{self.early_stopping_patience}' if self.early_stopping_patience else 'N/A'
                })

                # Early stopping check
                if self.early_stopping_patience is not None:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                        # Save best model state
                        best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    else:
                        patience_counter += 1
                        if patience_counter >= self.early_stopping_patience:
                            if self.verbose:
                                epoch_iterator.write(f"Early stopping at epoch {epoch+1}")
                            break
            else:
                # Update progress bar (no validation)
                epoch_iterator.set_postfix({'train_loss': f'{epoch_loss:.4f}'})

        # Restore best model if early stopping was used
        if best_model_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
            if self.verbose:
                print(f"Restored best model with val_loss: {best_val_loss:.4f}")

        self.is_trained = True
        self.history = {
            'train_loss': train_losses,
            'val_loss': val_losses if val_losses else None
        }
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the PyTorch model."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_t).cpu().numpy().flatten()
        return predictions

    def get_params(self) -> Dict[str, Any]:
        """Return model parameters."""
        return {
            'name': self.name,
            'lr': self.lr,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'device': self.device,
            'early_stopping_patience': self.early_stopping_patience,
            'weight_decay': self.weight_decay
        }


class SklearnModelWrapper(BaseModelWrapper):
    """Wrapper for scikit-learn models."""

    def __init__(self, name: str, model, **model_params):
        """
        Initialize scikit-learn model wrapper.

        Args:
            name: Model name for tracking
            model: Scikit-learn model class (not instance)
            **model_params: Parameters to pass to the model
        """
        super().__init__(name)
        self.model_class = model
        self.model_params = model_params
        self.model = model(**model_params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Train the scikit-learn model."""
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Calculate training metrics
        train_pred = self.model.predict(X_train)
        train_mse = np.mean((train_pred - y_train) ** 2)

        history = {'train_mse': train_mse}

        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_mse = np.mean((val_pred - y_val) ** 2)
            history['val_mse'] = val_mse

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the scikit-learn model."""
        return self.model.predict(X)

    def get_params(self) -> Dict[str, Any]:
        """Return model parameters."""
        return {
            'name': self.name,
            'model_class': self.model_class.__name__,
            **self.model_params
        }
