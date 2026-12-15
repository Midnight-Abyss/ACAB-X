import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_ternary_default_block_size_handles_partial_packing_group(self):
        torch.manual_seed(7)
        x = torch.randn(1024)
        packed, scales = Quantizers.quantize_ternary(x)  # default block_size=256
        reconstructed = Quantizers.dequantize_ternary(packed, scales, 256, x.numel())
        self.assertEqual(reconstructed.shape, x.shape)
        self.assertTrue(torch.isfinite(reconstructed).all())

    def test_quantizers_round_trip_odd_lengths_across_block_sizes(self):
        torch.manual_seed(11)
        cases = [
            (
                "binary",
                Quantizers.quantize_binary,
                Quantizers.dequantize_binary,
                [8, 16, 32],
            ),
            (
                "ternary",
                Quantizers.quantize_ternary,
                Quantizers.dequantize_ternary,
                [5, 10, 17, 32],
            ),
            ("int4", Quantizers.quantize_int4, Quantizers.dequantize_int4, [2, 4, 16]),
            ("nf4", Quantizers.quantize_nf4, Quantizers.dequantize_nf4, [2, 4, 16]),
        ]

        for length in (1, 3, 7, 15, 31, 63, 127, 257):
            values = torch.randn(length)
            for name, quantize, dequantize, block_sizes in cases:
                for block_size in block_sizes:
                    with self.subTest(
                        format=name, length=length, block_size=block_size
                    ):
                        packed, scales = quantize(values, block_size)
                        restored = dequantize(packed, scales, block_size, length)
                        self.assertEqual(restored.shape, values.shape)
                        self.assertTrue(torch.isfinite(restored).all())

    def test_binary_rejects_unaligned_block_size(self):
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            Quantizers.quantize_binary(torch.randn(64), block_size=10)

    def test_int4_rejects_odd_block_size(self):
        with self.assertRaisesRegex(ValueError, "divisible by 2"):
            Quantizers.quantize_int4(torch.randn(64), block_size=7)

    def test_nf4_rejects_odd_block_size(self):
        with self.assertRaisesRegex(ValueError, "divisible by 2"):
            Quantizers.quantize_nf4(torch.randn(64), block_size=7)

    def test_quantizers_reject_empty_and_multidimensional_inputs(self):
        with self.assertRaisesRegex(ValueError, "empty tensor"):
            Quantizers.quantize_binary(torch.tensor([]))
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            Quantizers.quantize_int4(torch.randn(2, 4))

    def test_dequantizers_reject_malformed_packed_buffers_before_backend_calls(self):
        cases = [
            (Quantizers.dequantize_binary, 256, 32),
            (Quantizers.dequantize_ternary, 256, 52),
            (Quantizers.dequantize_int4, 64, 32),
            (Quantizers.dequantize_nf4, 64, 32),
        ]
        for dequantize, block_size, valid_width in cases:
            with self.subTest(method=dequantize.__name__):
                packed = torch.zeros((1, valid_width - 1), dtype=torch.uint8)
                scales = torch.ones((1, 1), dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, "packed tensor width"):
                    dequantize(packed, scales, block_size, block_size)

    def test_dequantizers_reject_invalid_scales_and_original_sizes(self):
        packed = torch.zeros((1, 32), dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "scales shape"):
            Quantizers.dequantize_int4(packed, torch.ones((2, 1)), 64, 64)
        with self.assertRaisesRegex(ValueError, "original_size"):
            Quantizers.dequantize_int4(packed, torch.ones((1, 1)), 64, 65)
        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            Quantizers.dequantize_int4(packed, torch.tensor([[float("nan")]]), 64, 64)

    def test_quantizers_reject_finite_float64_values_that_overflow_float32(self):
        tensor = torch.tensor([1.0e300, -1.0e300], dtype=torch.float64)
        for quantize in (
            Quantizers.quantize_binary,
            Quantizers.quantize_ternary,
            Quantizers.quantize_int4,
            Quantizers.quantize_nf4,
        ):
            with self.subTest(operation=quantize.__name__):
                with self.assertRaisesRegex(
                    ValueError, "representable as finite float32"
                ):
                    quantize(tensor, 8)

    def test_binary_scale_remains_finite_for_large_float32_values(self):
        tensor = torch.tensor([3.0e38, -3.0e38], dtype=torch.float32)
        packed, scales = Quantizers.quantize_binary(tensor, block_size=8)
        self.assertTrue(torch.isfinite(scales).all())
        self.assertAlmostEqual(float(scales[0, 0]), 7.5e37, delta=1.0e32)

    def test_quantizers_reject_non_finite_input_before_backend_calls(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                tensor = torch.tensor([1.0, value, 2.0])
                for quantize in (
                    Quantizers.quantize_binary,
                    Quantizers.quantize_ternary,
                    Quantizers.quantize_int4,
                    Quantizers.quantize_nf4,
                ):
                    with self.assertRaisesRegex(ValueError, "finite values"):
                        quantize(tensor, 8)

    def test_rust_backend_matches_cpu_fallback_on_deterministic_vectors(self):
        from pathlib import Path

        previous_loaded = Quantizers._rust_loaded
        previous_library = Quantizers._rust_lib
        if not Quantizers._rust_loaded or Quantizers._rust_lib is None:
            kernel_dir = (
                Path(__file__).resolve().parents[1] / "kernels" / "target" / "release"
            )
            for library_name in (
                "libacabx_kernels.so",
                "libacabx_kernels.dylib",
                "acabx_kernels.dll",
            ):
                candidate = kernel_dir / library_name
                if candidate.is_file():
                    Quantizers.load_rust_backend(str(candidate))
                    break
        if not Quantizers._rust_loaded or Quantizers._rust_lib is None:
            self.skipTest(
                "compiled Rust backend is not available in this test environment"
            )

        cases = [
            ("binary", Quantizers.quantize_binary, Quantizers.dequantize_binary, 8),
            ("ternary", Quantizers.quantize_ternary, Quantizers.dequantize_ternary, 5),
            ("int4", Quantizers.quantize_int4, Quantizers.dequantize_int4, 2),
        ]
        rust_library = Quantizers._rust_lib
        try:
            for seed in range(8):
                generator = torch.Generator().manual_seed(20261213 + seed)
                for length in (1, 7, 31, 257, 1001):
                    original = torch.randn(length, generator=generator)
                    if length >= 4:
                        original[:4] = torch.tensor([0.0, -0.0, 1.0e-6, -1.0e-6])
                    for name, quantize, dequantize, block_size in cases:
                        with self.subTest(
                            seed=seed, length=length, format=name
                        ):
                            Quantizers._rust_loaded = True
                            Quantizers._rust_lib = rust_library
                            native_packed, native_scales = quantize(
                                original, block_size
                            )
                            native_restored = dequantize(
                                native_packed,
                                native_scales,
                                block_size,
                                original.numel(),
                            )

                            Quantizers._rust_loaded = False
                            cpu_packed, cpu_scales = quantize(original, block_size)
                            cpu_restored = dequantize(
                                cpu_packed,
                                cpu_scales,
                                block_size,
                                original.numel(),
                            )

                            self.assertTrue(torch.equal(native_packed, cpu_packed))
                            torch.testing.assert_close(
                                native_scales, cpu_scales, rtol=1e-5, atol=1e-6
                            )
                            torch.testing.assert_close(
                                native_restored,
                                cpu_restored,
                                rtol=1e-5,
                                atol=1e-6,
                            )
        finally:
            Quantizers._rust_lib = previous_library
            Quantizers._rust_loaded = previous_loaded


class TestRustFfiStatus(unittest.TestCase):
    def test_nonzero_rust_status_is_never_returned_as_valid_output(self):
        fake_library = SimpleNamespace(
            **{
                name: (lambda *_args: -7)
                for name in (
                    "quantize_binary",
                    "dequantize_binary",
                    "quantize_ternary",
                    "dequantize_ternary",
                    "quantize_int4",
                    "dequantize_int4",
                )
            }
        )
        cases = [
            (Quantizers.quantize_binary, (torch.randn(8),), {"block_size": 8}),
            (
                Quantizers.dequantize_binary,
                (torch.zeros((1, 1), dtype=torch.uint8), torch.ones((1, 1))),
                {"block_size": 8, "original_size": 8},
            ),
            (Quantizers.quantize_ternary, (torch.randn(5),), {"block_size": 5}),
            (
                Quantizers.dequantize_ternary,
                (torch.zeros((1, 1), dtype=torch.uint8), torch.ones((1, 1))),
                {"block_size": 5, "original_size": 5},
            ),
            (Quantizers.quantize_int4, (torch.randn(2),), {"block_size": 2}),
            (
                Quantizers.dequantize_int4,
                (torch.zeros((1, 1), dtype=torch.uint8), torch.ones((1, 1))),
                {"block_size": 2, "original_size": 2},
            ),
        ]
        with (
            patch.object(Quantizers, "_rust_loaded", True),
            patch.object(Quantizers, "_rust_lib", fake_library),
        ):
            for operation, args, kwargs in cases:
                with self.subTest(operation=operation.__name__):
                    with self.assertRaisesRegex(RuntimeError, "failed with status -7"):
                        operation(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
