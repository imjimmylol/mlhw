# Project Refactoring Guide

## Overview

This project has been refactored to use **configuration-based model management** instead of hardcoded model definitions. This makes it much easier to:

- Add new model configurations without changing code
- Run different experiment sets quickly
- Share and reproduce experiments
- Organize and document model hyperparameters

## New Project Structure

```
intro-ml-2025-nccu-task3/
├── configs/                        # Configuration files (NEW)
│   ├── README.md                   # Configuration documentation
│   ├── default.yaml                # All models
│   ├── quick.yaml                  # Quick test (4 models)
│   ├── pytorch_only.yaml           # PyTorch models only
│   └── sklearn_only.yaml           # Scikit-learn models only
├── src/
│   ├── model_factory.py            # Model creation from config (NEW)
│   ├── mlp_family.py               # PyTorch model architectures
│   ├── model_wrappers.py           # Unified model interface
│   └── experiment_manager.py       # Experiment tracking
├── run_comparison.py               # Main script (REFACTORED)
└── requirements.txt                # Dependencies (UPDATED)
```

## Migration from Old to New

### Before (Hardcoded Models)

The old `run_comparison.py` had 330+ lines with hardcoded model definitions:

```python
def create_pytorch_models(input_dim, device):
    models = []
    models.append(
        PyTorchModelWrapper(
            name='SimpleRegressor_64',
            model=SimpleRegressor(input_dim=input_dim, hidden_dim=64),
            lr=0.001,
            batch_size=256,
            epochs=100,
            # ... more parameters
        )
    )
    # ... repeated 20+ times for different models
    return models
```

Problems:
- Hard to modify hyperparameters
- No easy way to run subsets of models
- Lots of repetitive code
- Poor separation of configuration and logic

### After (Configuration-Based)

Now `run_comparison.py` is just 180 lines and reads from YAML configs:

```python
# Load configuration
config = load_config('configs/default.yaml')

# Create models from config
factory = ModelFactory(input_dim=input_dim, device=device)
models = factory.create_models_from_config(
    pytorch_configs=config['pytorch_models'],
    sklearn_configs=config['sklearn_models'],
    default_training=config['training']
)
```

Benefits:
- Clean separation of config and code
- Easy to create new experiments
- Self-documenting configurations
- Can version control experiment settings

## Usage Examples

### Basic Usage

```bash
# Run with default configuration (all models)
python run_comparison.py

# Quick test with minimal models
python run_comparison.py --quick

# Only PyTorch models
python run_comparison.py --pytorch-only

# Only scikit-learn models
python run_comparison.py --sklearn-only
```

### Custom Configuration

```bash
# Use a specific config file
python run_comparison.py --config configs/my_experiment.yaml

# Override specific settings
python run_comparison.py --quick --batch-size 128 --early-stopping-patience 5
```

### Command-Line Overrides

You can override config settings from the command line:

```bash
python run_comparison.py \
    --config configs/default.yaml \
    --data-path data/custom_data.csv \
    --test-size 0.15 \
    --batch-size 128 \
    --early-stopping-patience 10
```

## Creating New Experiments

### 1. Create a Config File

```bash
cp configs/default.yaml configs/my_experiment.yaml
```

### 2. Edit the Configuration

```yaml
# configs/my_experiment.yaml
experiment:
  data_path: "data/task3_train.csv"
  test_size: 0.2
  random_state: 42

training:
  early_stopping_patience: 5
  batch_size: 128
  epochs: 150
  lr: 0.0005

pytorch_models:
  - name: "CustomResNet_Deep"
    type: "ResidualRegressor"
    params:
      hidden_dim: 128
      n_blocks: 8
    training:
      lr: 0.001
      weight_decay: 0.0001
```

### 3. Run Your Experiment

```bash
python run_comparison.py --config configs/my_experiment.yaml
```

## Adding New Model Types

### 1. Define the Model Class

Add to `src/mlp_family.py`:

```python
class MyNewRegressor(nn.Module):
    def __init__(self, input_dim, custom_param=128):
        super().__init__()
        # Your architecture here

    def forward(self, x):
        # Your forward pass
        return x
```

### 2. Register in Model Factory

Add to `src/model_factory.py`:

```python
PYTORCH_MODEL_REGISTRY = {
    'SimpleRegressor': SimpleRegressor,
    # ... existing models
    'MyNewRegressor': MyNewRegressor,  # Add this line
}
```

### 3. Use in Config

Add to your YAML config:

```yaml
pytorch_models:
  - name: "MyNewModel_v1"
    type: "MyNewRegressor"
    params:
      custom_param: 256
    training:
      lr: 0.001
```

## Configuration Reference

See [configs/README.md](configs/README.md) for detailed configuration documentation.

## Key Features

### 1. Model Factory Pattern
- Centralized model creation
- Registry-based architecture
- Easy to extend with new models

### 2. Configuration Hierarchy
- Global training defaults
- Per-model overrides
- Command-line overrides

### 3. Error Handling
- Graceful failures for individual models
- Helpful error messages
- Config validation

### 4. Flexibility
- Mix PyTorch and sklearn models
- Run any subset of models
- Override any parameter

## Best Practices

1. **Version Control Configs** - Keep configs in git to track experiments
2. **Descriptive Names** - Use clear model names like `ResNet_4blocks_h64_dropout0.3`
3. **Document Experiments** - Add comments in YAML for experiment rationale
4. **Start Small** - Use `quick.yaml` for initial testing
5. **Organize Results** - Results are timestamped automatically

## Troubleshooting

### Config file not found
```
Error: Configuration file not found: configs/my_config.yaml
```
→ Check file path and spelling

### Unknown model type
```
ValueError: Unknown PyTorch model type: MyModel
```
→ Make sure the model is registered in `PYTORCH_MODEL_REGISTRY`

### Missing parameters
```
TypeError: __init__() missing required argument: 'hidden_dim'
```
→ Check that all required parameters are in the config

## Performance Tips

1. Use `--quick` for rapid iteration
2. Reduce `batch_size` if running out of memory
3. Increase `early_stopping_patience` for better convergence
4. Use `epochs: 50` for quick experiments, `epochs: 200` for final runs

## What Changed

| File | Status | Changes |
|------|--------|---------|
| `run_comparison.py` | **Refactored** | Now uses config files, reduced from 489 to 180 lines |
| `src/model_factory.py` | **New** | Factory pattern for creating models from config |
| `configs/*.yaml` | **New** | Configuration files for different experiment types |
| `configs/README.md` | **New** | Documentation for config format |
| `requirements.txt` | **Updated** | Added `pyyaml` and `tqdm` |

## Backward Compatibility

The old `run_comparison.py` functionality is preserved:
- `--quick` still works (now uses `configs/quick.yaml`)
- `--pytorch-only` still works (now uses `configs/pytorch_only.yaml`)
- `--sklearn-only` still works (now uses `configs/sklearn_only.yaml`)
- All command-line arguments still work as overrides

## Next Steps

1. Install new dependencies: `pip install -r requirements.txt`
2. Test with quick config: `python run_comparison.py --quick`
3. Review generated configs in `configs/` directory
4. Create your own custom configs for experiments
5. Enjoy cleaner, more maintainable code!
