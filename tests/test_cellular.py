import unittest
import torch
import torch.nn as nn
from runtime.cellular_layer import CellularLayer
from optimizers.compressed_optimizers import CompressedAdamW, SignSGD

class TestCellularLearning(unittest.TestCase):
    def test_cellular_forward_backward(self):
        torch.manual_seed(42)
        batch_size = 4
        in_features = 8
        out_features = 4
        num_classes = 3

        # Create base module
        linear = nn.Linear(in_features, out_features)
        
        # Wrap in cellular layer
        cell_layer = CellularLayer(
            base_layer=linear,
            local_dim=out_features,
            target_dim=num_classes,
            learning_algo="local_error",
            optimizer_type="adamw_int4"
        )

        # Generate inputs & mock targets
        inputs = torch.randn(batch_size, in_features)
        targets = torch.randint(0, num_classes, (batch_size,))

        # Verify initial weight state
        initial_weight = cell_layer.base_layer.weight.clone()

        # Run forward pass (train mode triggers weight update)
        cell_layer.train()
        outputs = cell_layer(inputs, targets)

        # Verify weights were updated locally
        updated_weight = cell_layer.base_layer.weight
        self.assertFalse(torch.equal(initial_weight, updated_weight))

        # Verify activation eviction (gradient graph is cut)
        self.assertFalse(outputs.requires_grad)
        self.assertIsNone(outputs.grad_fn)

    def test_sign_sgd_optimizer(self):
        torch.manual_seed(42)
        w = nn.Parameter(torch.tensor([2.0, -1.0]))
        optimizer = SignSGD([w], lr=0.1)

        # Fake gradients
        w.grad = torch.tensor([10.5, -0.1])
        optimizer.step()

        # Expected: w_new = w_old - lr * sign(grad)
        # w[0]: 2.0 - 0.1 * sign(10.5) = 1.9
        # w[1]: -1.0 - 0.1 * sign(-0.1) = -0.9
        self.assertAlmostEqual(w[0].item(), 1.9)
        self.assertAlmostEqual(w[1].item(), -0.9)

if __name__ == "__main__":
    unittest.main()
