import unittest
# pyrefly: ignore [missing-import]
import torch
from runtime.quantizers import Quantizers

class TestQuantizers(unittest.TestCase):
    def test_binary_quantization(self):
        torch.manual_seed(42)
        size = 1024
        block_size = 256
        x = torch.randn(size)

        # Quantize
        packed, scales = Quantizers.quantize_binary(x, block_size)
        
        # Check shapes
        self.assertEqual(packed.shape, (size // block_size, block_size // 8))
        self.assertEqual(scales.shape, (size // block_size, 1))

        # Dequantize
        x_hat = Quantizers.dequantize_binary(packed, scales, block_size, size)
        self.assertEqual(x_hat.shape, (size,))

        # Verify sign correctness
        original_sign = torch.sign(x)
        quantized_sign = torch.sign(x_hat)
        # For values near 0, sign might vary due to precision, but general signs should match
        sign_agreement = torch.mean((original_sign == quantized_sign).float())
        self.assertGreater(sign_agreement, 0.95)

    def test_ternary_quantization(self):
        torch.manual_seed(42)
        size = 1000
        block_size = 250
        x = torch.randn(size)

        # Quantize
        packed, scales = Quantizers.quantize_ternary(x, block_size)

        # Dequantize
        x_hat = Quantizers.dequantize_ternary(packed, scales, block_size, size)
        self.assertEqual(x_hat.shape, (size,))

        # Verify mean absolute error is reasonable (since ternary has 3 levels)
        mae = torch.mean(torch.abs(x - x_hat))
        self.assertLess(mae, 0.8)

    def test_int4_quantization(self):
        torch.manual_seed(42)
        size = 512
        block_size = 64
        x = torch.randn(size)

        # Quantize
        packed, scales = Quantizers.quantize_int4(x, block_size)

        # Dequantize
        x_hat = Quantizers.dequantize_int4(packed, scales, block_size, size)
        self.assertEqual(x_hat.shape, (size,))

        # Verify INT4 reconstruction error is small
        mae = torch.mean(torch.abs(x - x_hat))
        self.assertLess(mae, 0.15)

    def test_nf4_quantization(self):
        torch.manual_seed(42)
        size = 512
        block_size = 64
        x = torch.randn(size)

        # Quantize
        packed, scales = Quantizers.quantize_nf4(x, block_size)

        # Dequantize
        x_hat = Quantizers.dequantize_nf4(packed, scales, block_size, size)
        self.assertEqual(x_hat.shape, (size,))

        # Verify NF4 reconstruction error is small
        mae = torch.mean(torch.abs(x - x_hat))
        self.assertLess(mae, 0.15)

if __name__ == "__main__":
    unittest.main()
