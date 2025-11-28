# Model Configuration Files

This directory contains YAML configuration files for defining model comparison experiments.

## Available Configurations

- **default.yaml** - Full set of all PyTorch and scikit-learn models
- **quick.yaml** - Minimal set for quick testing (2 PyTorch + 2 sklearn models)
- **pytorch_only.yaml** - Only PyTorch models
- **sklearn_only.yaml** - Only scikit-learn models

## Configuration File Structure

```yaml
# Experiment settings
experiment:
  data_path: "data/task3_train.csv"
  test_size: 0.2
  random_state: 42
  results_dir: "results"

# Default training settings for PyTorch models
training:
  early_stopping_patience: 1
  batch_size: 256
  epochs: 100
  lr: 0.001

# PyTorch models
pytorch_models:
  - name: "ModelName"           # Unique identifier
    type: "SimpleRegressor"     # Model class name
    params:                     # Model-specific parameters
      hidden_dim: 64
    training:                   # Optional: override default training settings
      lr: 0.001
      weight_decay: 0.0001

# Scikit-learn models
sklearn_models:
  - name: "RandomForest_100"
    type: "RandomForestRegressor"
    params:
      n_estimators: 100
      max_depth: 10
      random_state: 42
```

## Available Model Types

### PyTorch Models
- `SimpleRegressor` - Basic MLP with 2 hidden layers
  - Parameters: `hidden_dim`
- `ResidualRegressor` - Residual network with skip connections
  - Parameters: `hidden_dim`, `n_blocks`
- `PyramidRegressor` - Progressive narrowing architecture
  - Parameters: `base_dim`
- `AttentionResidualRegressor` - Residual network with attention mechanism
  - Parameters: `hidden_dim`, `n_blocks`
- `RegularizedResidualRegressor` - Heavily regularized residual network
  - Parameters: `hidden_dim`, `n_blocks`, `dropout`
  - Training: Should use `weight_decay` in training config
- `BatchNormResidualRegressor` - Residual network with batch normalization
  - Parameters: `hidden_dim`, `n_blocks`

### Scikit-learn Models
- `RandomForestRegressor`
- `GradientBoostingRegressor`
- `Ridge`
- `Lasso`

## Creating Custom Configurations

1. Copy an existing config file (e.g., `default.yaml`)
2. Modify the model list to include only the models you want
3. Adjust hyperparameters as needed
4. Save with a descriptive name

Example custom config:

```yaml
# my_experiment.yaml
experiment:
  data_path: "data/task3_train.csv"
  test_size: 0.15
  random_state: 123
  results_dir: "results"

training:
  early_stopping_patience: 5
  batch_size: 128
  epochs: 200
  lr: 0.0005

pytorch_models:
  - name: "CustomResNet"
    type: "ResidualRegressor"
    params:
      hidden_dim: 128
      n_blocks: 6
    training:
      lr: 0.001
      weight_decay: 0.0005

sklearn_models:
  - name: "CustomRF"
    type: "RandomForestRegressor"
    params:
      n_estimators: 500
      max_depth: 20
      random_state: 123
```

Then run with:
```bash
python run_comparison.py --config configs/my_experiment.yaml
```

## Training Parameters

PyTorch training parameters that can be specified:
- `lr` - Learning rate (default: 0.001)
- `batch_size` - Batch size (default: 256)
- `epochs` - Maximum epochs (default: 100)
- `early_stopping_patience` - Stop if no improvement for N epochs (default: 1)
- `weight_decay` - L2 regularization coefficient (default: 0.0)
- `verbose` - Show tqdm progress bars during training (default: true)

Parameters can be set at two levels:
1. Global level in `training` section (applies to all PyTorch models)
2. Per-model level in each model's `training` section (overrides global)
