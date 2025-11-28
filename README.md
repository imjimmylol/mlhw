# Model Comparison Pipeline

Flexible pipeline for comparing machine learning models from different frameworks (PyTorch, scikit-learn) on the same dataset with consistent train/validation splits.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Comparison

```bash
# Full comparison (10 models: 5 PyTorch + 5 scikit-learn)
python run_comparison.py

# Quick test (4 models)
python run_comparison.py --quick

# Only PyTorch models
python run_comparison.py --pytorch-only

# Current best fal RMSE
python run_comparison.py --batch-size 64 --early-stopping-patience 30 --pytorch-only 

# Only scikit-learn models
python run_comparison.py --sklearn-only
```

### 3. Try the Demo

```bash
# Interactive demo showing how to create custom experiments
python demo_custom_experiment.py
```

## Project Structure

```
├── data/
│   └── task3_train.csv              # Training data
│
├── src/                              # Core library
│   ├── mlp_family.py                # PyTorch model architectures
│   ├── model_wrappers.py            # Unified interface for all models
│   └── experiment_manager.py        # Experiment orchestration
│
├── experiments/
│   ├── compare_models.py            # Comprehensive comparison script
│   └── README.md                    # Experiments documentation
│
├── results/                          # Experiment outputs (JSON files)
│
├── run_comparison.py                # Main entry point (run from root)
├── demo_custom_experiment.py        # Tutorial/demo script
└── requirements.txt                 # Python dependencies
```

## How It Works

### 1. Unified Model Interface

All models (PyTorch and scikit-learn) use the same interface:

```python
from model_wrappers import PyTorchModelWrapper, SklearnModelWrapper

# Wrap any PyTorch model
pytorch_model = PyTorchModelWrapper(
    name='MyModel',
    model=SimpleRegressor(input_dim=9),
    lr=0.001,
    epochs=100
)

# Wrap any scikit-learn model
sklearn_model = SklearnModelWrapper(
    name='RandomForest',
    model=RandomForestRegressor,
    n_estimators=100
)
```

### 2. Consistent Experiments

The `ExperimentManager` ensures fair comparison:

```python
from experiment_manager import ExperimentManager

# Initialize (data is split once)
exp_manager = ExperimentManager(
    data_path='data/task3_train.csv',
    test_size=0.2,
    random_state=42
)

# All models use the SAME train/val split
exp_manager.run_experiment(pytorch_model)
exp_manager.run_experiment(sklearn_model)

# Compare results
exp_manager.compare_results(metric='val_rmse')
```

### 3. Automatic Metrics

For each model, these metrics are computed:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of Determination)
- **Training Time**

Both training and validation metrics are reported.

## Creating Custom Experiments

### Example 1: Compare Simple vs Residual Networks

```python
from mlp_family import SimpleRegressor, ResidualRegressor
from model_wrappers import PyTorchModelWrapper
from experiment_manager import ExperimentManager

# Setup
exp_manager = ExperimentManager(data_path='data/task3_train.csv')
X_train, X_val, y_train, y_val = exp_manager.get_data_splits()
input_dim = X_train.shape[1]

# Model WITHOUT ResBlocks
simple = PyTorchModelWrapper(
    name='Simple_MLP',
    model=SimpleRegressor(input_dim=input_dim, hidden_dim=64),
    lr=0.001,
    epochs=100
)

# Model WITH ResBlocks
residual = PyTorchModelWrapper(
    name='Residual_MLP',
    model=ResidualRegressor(input_dim=input_dim, hidden_dim=64, n_blocks=2),
    lr=0.001,
    epochs=100
)

# Compare
exp_manager.run_experiment(simple)
exp_manager.run_experiment(residual)
exp_manager.compare_results()
```

### Example 2: Add Your Own Scikit-learn Model

```python
from sklearn.svm import SVR
from model_wrappers import SklearnModelWrapper

# Wrap any scikit-learn regressor
svm_model = SklearnModelWrapper(
    name='SVM',
    model=SVR,
    kernel='rbf',
    C=1.0
)

exp_manager.run_experiment(svm_model)
```

### Example 3: Add Your Own PyTorch Architecture

1. Define your model in `src/mlp_family.py`:

```python
class MyCustomModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        # Your architecture here

    def forward(self, x):
        # Your forward pass
        return output
```

2. Use it in your experiment:

```python
from mlp_family import MyCustomModel
from model_wrappers import PyTorchModelWrapper

model = PyTorchModelWrapper(
    name='MyCustomModel',
    model=MyCustomModel(input_dim=9),
    lr=0.001,
    epochs=100
)

exp_manager.run_experiment(model)
```

## Command-Line Options

```bash
python run_comparison.py --help

Options:
  --quick              Run quick comparison (fewer models)
  --pytorch-only       Only run PyTorch models
  --sklearn-only       Only run scikit-learn models
  --data-path PATH     Path to training data (default: data/task3_train.csv)
  --test-size FLOAT    Validation set size (default: 0.2)
  --random-state INT   Random seed (default: 42)
```

## Output

### Console Output

The comparison shows a table like this:

```
================================================================================
COMPARISON OF ALL EXPERIMENTS (sorted by val_rmse)
================================================================================

Experiment                 Model                 Train RMSE  Val RMSE  Train R²  Val R²  Time (s)
ResidualRegressor_2blocks  ResidualRegressor_2   245.12      268.45    0.892     0.874   12.34
RandomForest_200           RandomForest_200      189.34      275.89    0.924     0.867   5.67
SimpleRegressor_64         SimpleRegressor_small 256.78      281.23    0.883     0.861   8.90
...
```

### JSON Results

Results are saved to `results/experiment_results_TIMESTAMP.json`:

```json
[
  {
    "experiment_name": "ResidualRegressor_2blocks",
    "model_name": "ResidualRegressor_2blocks",
    "metrics": {
      "train_rmse": 245.12,
      "val_rmse": 268.45,
      "train_r2": 0.892,
      "val_r2": 0.874
    },
    "training_time": 12.34,
    "model_params": {...}
  }
]
```

## Key Features

✓ **Framework Agnostic** - Use PyTorch, scikit-learn, or both
✓ **Fair Comparison** - Same train/val split for all models
✓ **Easy to Extend** - Add new models in just a few lines
✓ **Comprehensive Metrics** - RMSE, MAE, R², training time
✓ **Reproducible** - Fixed random seeds
✓ **Results Tracking** - Save experiments as JSON

## Comparing ResBlocks vs No ResBlocks

This was your original question! Here's the answer:

```python
# Run the comparison
python run_comparison.py

# Look for these models in the results:
# - SimpleRegressor_64     (NO ResBlocks)
# - ResidualRegressor_2blocks  (WITH ResBlocks)

# The comparison table will show which performs better!
```

The pipeline ensures both models:
- Use the same train/validation split
- Are evaluated on the same metrics
- Have results saved for later analysis

## Further Customization

See `demo_custom_experiment.py` for a detailed walkthrough of:
- Creating the experiment manager
- Adding individual models
- Comparing specific models
- Accessing results programmatically
- Saving and loading results
