import unittest
import torch

from runtime.quantizers import Quantizers


class TestQuantizerInputValidation(unittest.TestCase):
    def test_integer_tensors_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "floating-point dtype"):
            Quantizers.quantize_int4(torch.tensor([1, 2, 3, 4]), block_size=4)

    def test_float_tensor_remains_accepted(self):
        packed, scales = Quantizers.quantize_int4(
            torch.tensor([1.0, -1.0, 0.5, -0.5]), block_size=4
        )
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(scales.shape, (1, 1))
