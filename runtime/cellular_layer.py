# ACAB-X Cellular Learning Layer
# Replaces global backpropagation with local error learning and immediate activation eviction.
# Achieves O(1) activation memory growth with respect to model depth.

import torch
import torch.nn as nn
from optimizers.compressed_optimizers import CompressedAdamW, SignSGD


class CellularLayer(nn.Module):
    """
    CellularLayer wraps a standard neural network module (e.g. nn.Linear) and trains
    it locally using Local Error Learning or Forward-Forward goodness, detaching gradients
    immediately to achieve constant activation memory footprint.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        local_dim: int,
        target_dim: int = None,
        learning_algo: str = "local_error",
        lr: float = 1e-3,
        optimizer_type: str = "adamw_int4",
    ):
        super().__init__()
        self.base_layer = base_layer
        self.learning_algo = learning_algo
        self.lr = lr

        # Local classifier / projection head for local loss calculation
        if target_dim is not None:
            self.local_head = nn.Linear(local_dim, target_dim)
        else:
            self.local_head = None

        # Local optimizer
        params = list(self.base_layer.parameters())
        if self.local_head is not None:
            params += list(self.local_head.parameters())

        if optimizer_type == "adamw_int4":
            self.optimizer = CompressedAdamW(params, lr=lr)
        elif optimizer_type == "sign_sgd":
            self.optimizer = SignSGD(params, lr=lr)
        else:
            self.optimizer = torch.optim.SGD(params, lr=lr)

        self.loss_fn = nn.CrossEntropyLoss() if target_dim is not None else nn.MSELoss()

    def forward(self, x: torch.Tensor, targets: torch.Tensor = None) -> torch.Tensor:
        """
        Executes forward pass, computes local loss, performs a local backward pass,
        updates weights, and detaches the activation to prevent global backpropagation.
        """
        # 1. Compute layer outputs
        y = self.base_layer(x)

        if self.training and targets is not None:
            # 2. Local learning step
            if self.learning_algo == "local_error" and self.local_head is not None:
                self.optimizer.zero_grad()
                # Local prediction
                preds = self.local_head(y)
                # Flatten to handle sequence dimensions safely
                if isinstance(self.loss_fn, nn.CrossEntropyLoss):
                    loss = self.loss_fn(
                        preds.view(-1, preds.size(-1)), targets.view(-1)
                    )
                else:
                    loss = self.loss_fn(preds.view(-1), targets.view(-1))
                # Local backpropagation
                loss.backward()
                # Update local layer weights
                self.optimizer.step()

            elif self.learning_algo == "forward_forward":
                # Hinton's Forward-Forward goodness implementation:
                # Maximize goodness (sum of squares) for positive data, minimize for negative data.
                # In this stub we implement goodness maximization over local activations.
                self.optimizer.zero_grad()
                goodness = torch.mean(y**2, dim=-1)
                # Target high goodness
                loss = torch.mean((goodness - 1.0) ** 2)
                loss.backward()
                self.optimizer.step()

        # 3. CRITICAL: Detach activation to evict computation graph immediately.
        # This keeps the graph depth constant at 1 layer, preventing RAM/GPU memory accumulation.
        return y.detach()
