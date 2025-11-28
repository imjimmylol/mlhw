# Experiments

This directory contains experiment scripts for comparing different models.

## Quick Start

Run the comparison script:

```bash
cd experiments
python compare_models.py
```

This will:
- Train 10 different models (PyTorch + scikit-learn)
- Use the same train/validation split for all models
- Compare performance metrics
- Save results to `results/` directory

## How It Works

### 1. Model Wrappers (`src/model_wrappers.py`)

Provides a unified interface for different frameworks:

```python
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper

# Wrap a PyTorch model
pytorch_model = PyTorchModelWrapper(
    name='MyModel',
    model=SimpleRegressor(input_dim=9),
    lr=0.001,
    epochs=100
)

# Wrap a scikit-learn model
sklearn_model = SklearnModelWrapper(
    name='RandomForest',
    model=RandomForestRegressor,
    n_estimators=100
)
```

### 2. Experiment Manager (`src/experiment_manager.py`)

Handles consistent data splits and evaluation:

```python
from experiment_manager import ExperimentManager

# Initialize
exp_manager = ExperimentManager(
    data_path='data/task3_train.csv',
    test_size=0.2,
    random_state=42
)

# Run experiments
exp_manager.run_experiment(pytorch_model)
exp_manager.run_experiment(sklearn_model)

# Compare results
exp_manager.compare_results(metric='val_rmse')
```

## Adding Your Own Models

### PyTorch Models

1. Define your model architecture in `src/mlp_family.py`
2. Wrap it with `PyTorchModelWrapper`
3. Add to the models list in your experiment script

```python
from mlp_family import YourNewModel
from model_wrappers import PyTorchModelWrapper

model = PyTorchModelWrapper(
    name='YourNewModel',
    model=YourNewModel(input_dim=9, hidden_dim=64),
    lr=0.001,
    batch_size=32,
    epochs=100
)
```

### Scikit-learn Models

Simply wrap any scikit-learn regressor:

```python
from sklearn.tree import DecisionTreeRegressor
from model_wrappers import SklearnModelWrapper

model = SklearnModelWrapper(
    name='DecisionTree',
    model=DecisionTreeRegressor,
    max_depth=10,
    random_state=42
)
```

## Metrics Tracked

For each model, the following metrics are computed:

- **RMSE** (Root Mean Squared Error) - Lower is better
- **MAE** (Mean Absolute Error) - Lower is better
- **R²** (Coefficient of Determination) - Higher is better
- **Training Time** - In seconds

Both training and validation metrics are reported.

## Output

Results are saved as JSON files in `results/` directory with:
- All metrics for each model
- Model parameters
- Training history (for PyTorch models)
- Timestamps

## Customization

You can customize:
- Train/validation split ratio
- Random seed for reproducibility
- Early stopping patience (PyTorch models)
- Learning rate, batch size, epochs
- Any model-specific hyperparameters
