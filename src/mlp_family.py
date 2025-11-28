import torch
import torch.nn as nn

class SimpleRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.model(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))  # skip connection


class ResidualRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, n_blocks=2):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)


class PyramidBlock(nn.Module):
    """Residual block with dimension reduction."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.shortcut(x) + self.net(x))


class PyramidRegressor(nn.Module):
    """Progressive narrowing architecture: 128 -> 64 -> 32 -> 16 with residual connections."""
    def __init__(self, input_dim, base_dim=128):
        super().__init__()
        dims = [base_dim, base_dim // 2, base_dim // 4, base_dim // 8]

        self.input_layer = nn.Linear(input_dim, dims[0])
        self.blocks = nn.ModuleList([
            PyramidBlock(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        self.output_layer = nn.Linear(dims[-1], 1)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)


class AttentionLayer(nn.Module):
    """Simple attention mechanism to learn feature importance."""
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.attention(x)
        return x * weights


class AttentionResidualRegressor(nn.Module):
    """Residual regressor with attention mechanism for feature importance learning."""
    def __init__(self, input_dim, hidden_dim=64, n_blocks=4):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.attention = AttentionLayer(hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        x = self.attention(x)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)


class RegularizedResidualBlock(nn.Module):
    """Residual block with batch normalization and dropout."""
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.dropout(x) + self.net(x))


class RegularizedResidualRegressor(nn.Module):
    """Residual regressor with heavy regularization: batch normalization, dropout.
    L2 regularization (weight_decay) should be applied in the optimizer."""
    def __init__(self, input_dim, hidden_dim=32, n_blocks=4, dropout=0.3):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.input_bn = nn.BatchNorm1d(hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            RegularizedResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)
        ])
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.input_bn(x)
        x = torch.relu(x)
        x = self.input_dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)


class BatchNormResidualBlock(nn.Module):
    """Residual block with batch normalization only (no dropout)."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))


class BatchNormResidualRegressor(nn.Module):
    """Residual regressor with batch normalization only (no dropout).
    L2 regularization (weight_decay) can be applied in the optimizer."""
    def __init__(self, input_dim, hidden_dim=32, n_blocks=4):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.input_bn = nn.BatchNorm1d(hidden_dim)
        self.blocks = nn.ModuleList([
            BatchNormResidualBlock(hidden_dim) for _ in range(n_blocks)
        ])
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.input_bn(x)
        x = torch.relu(x)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)
