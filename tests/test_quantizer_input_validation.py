import unittest
import torch

from runtime.quantizers import Quantizers
import runtime.quantizers as quantizer_module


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

    def test_non_contiguous_input_matches_contiguous_reference(self):
        base = torch.tensor([1.0, 99.0, -1.0, 99.0, 0.5, 99.0, -0.5, 99.0])
        non_contiguous = base[::2]
        self.assertFalse(non_contiguous.is_contiguous())
        packed_view, scales_view = Quantizers.quantize_int4(
            non_contiguous, block_size=4
        )
        packed_copy, scales_copy = Quantizers.quantize_int4(
            non_contiguous.contiguous(), block_size=4
        )
        self.assertTrue(torch.equal(packed_view, packed_copy))
        self.assertTrue(torch.equal(scales_view, scales_copy))

    def test_accelerator_inputs_preserve_output_device_when_available(self):
        devices = []
        if torch.cuda.is_available():
            devices.append("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append("mps")
        if not devices:
            self.skipTest("No CUDA or MPS accelerator is available on this runner")
        for device in devices:
            with self.subTest(device=device):
                source = torch.tensor([1.0, -1.0, 0.5, -0.5], device=device)
                packed, scales = Quantizers.quantize_int4(source, block_size=4)
                self.assertEqual(packed.device.type, device)
                self.assertEqual(scales.device.type, device)

    def test_all_quantizers_reject_nonfinite_and_empty_inputs(self):
        operations = (
            ("binary", Quantizers.quantize_binary),
            ("ternary", Quantizers.quantize_ternary),
            ("int4", Quantizers.quantize_int4),
            ("nf4", Quantizers.quantize_nf4),
        )
        invalid_values = (
            torch.tensor([float("nan")] + [0.0] * 7),
            torch.tensor([float("inf")] + [0.0] * 7),
            torch.tensor([float("-inf")] + [0.0] * 7),
        )
        for name, operation in operations:
            with self.subTest(quantizer=name, input="empty"):
                with self.assertRaisesRegex(ValueError, "empty tensor"):
                    operation(torch.tensor([], dtype=torch.float32), block_size=8)
            for index, invalid in enumerate(invalid_values):
                with self.subTest(quantizer=name, input=index):
                    with self.assertRaisesRegex(ValueError, "finite values"):
                        operation(invalid, block_size=8)

    def test_all_quantizers_reject_boolean_and_invalid_block_sizes(self):
        operations = (
            ("binary", Quantizers.quantize_binary),
            ("ternary", Quantizers.quantize_ternary),
            ("int4", Quantizers.quantize_int4),
            ("nf4", Quantizers.quantize_nf4),
        )
        source = torch.arange(8, dtype=torch.float32)
        for name, operation in operations:
            with self.subTest(quantizer=name, block_size=True):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    operation(source, block_size=True)
            with self.subTest(quantizer=name, block_size=0):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    operation(source, block_size=0)

    def test_all_quantizers_reject_excessive_block_sizes_before_allocation(self):
        operations = (
            ("binary", Quantizers.quantize_binary),
            ("ternary", Quantizers.quantize_ternary),
            ("int4", Quantizers.quantize_int4),
            ("nf4", Quantizers.quantize_nf4),
        )
        source = torch.tensor([1.0, -1.0], dtype=torch.float32)
        for name, operation in operations:
            with self.subTest(quantizer=name):
                with self.assertRaisesRegex(ValueError, "must not exceed"):
                    operation(source, block_size=1 << 30)

    def test_all_dequantizers_reject_excessive_block_sizes_before_decoding(self):
        operations = (
            ("binary", Quantizers.dequantize_binary),
            ("ternary", Quantizers.dequantize_ternary),
            ("int4", Quantizers.dequantize_int4),
            ("nf4", Quantizers.dequantize_nf4),
        )
        packed = torch.zeros((1, 1), dtype=torch.uint8)
        scales = torch.ones((1, 1), dtype=torch.float32)
        for name, operation in operations:
            with self.subTest(quantizer=name):
                with self.assertRaisesRegex(ValueError, "must not exceed"):
                    operation(packed, scales, block_size=1 << 30, original_size=1)

    def test_all_dequantizers_reject_malformed_packed_metadata(self):
        cases = (
            (Quantizers.quantize_binary, Quantizers.dequantize_binary),
            (Quantizers.quantize_ternary, Quantizers.dequantize_ternary),
            (Quantizers.quantize_int4, Quantizers.dequantize_int4),
            (Quantizers.quantize_nf4, Quantizers.dequantize_nf4),
        )
        source = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75])
        for encoder, decoder in cases:
            with self.subTest(decoder=decoder.__name__, invalid="packed rank"):
                packed, scales = encoder(source, block_size=8)
                with self.assertRaisesRegex(ValueError, "two-dimensional"):
                    decoder(packed.flatten(), scales, block_size=8, original_size=8)
            with self.subTest(decoder=decoder.__name__, invalid="packed dtype"):
                with self.assertRaisesRegex(ValueError, "torch.uint8"):
                    decoder(
                        packed.to(torch.int16), scales, block_size=8, original_size=8
                    )
            with self.subTest(decoder=decoder.__name__, invalid="scale shape"):
                with self.assertRaisesRegex(ValueError, "scales shape"):
                    decoder(packed, scales.repeat(2, 1), block_size=8, original_size=8)
            with self.subTest(decoder=decoder.__name__, invalid="negative scale"):
                with self.assertRaisesRegex(ValueError, "finite, non-negative"):
                    decoder(
                        packed, -torch.ones_like(scales), block_size=8, original_size=8
                    )
            with self.subTest(decoder=decoder.__name__, invalid="nonfinite scale"):
                invalid_scales = scales.clone()
                invalid_scales[0, 0] = float("nan")
                with self.assertRaisesRegex(ValueError, "finite, non-negative"):
                    decoder(packed, invalid_scales, block_size=8, original_size=8)
            with self.subTest(decoder=decoder.__name__, invalid="original size"):
                with self.assertRaisesRegex(
                    ValueError, "between 1 and packed capacity"
                ):
                    decoder(packed, scales, block_size=8, original_size=9)

    def test_quantizers_reject_total_tensor_elements_before_processing(self):
        original_limit = quantizer_module._MAX_TENSOR_ELEMENTS
        quantizer_module._MAX_TENSOR_ELEMENTS = 7
        try:
            operations = (
                Quantizers.quantize_binary,
                Quantizers.quantize_ternary,
                Quantizers.quantize_int4,
                Quantizers.quantize_nf4,
            )
            source = torch.zeros(8, dtype=torch.float32)
            for operation in operations:
                with self.subTest(quantizer=operation.__name__):
                    with self.assertRaisesRegex(ValueError, "tensor element count"):
                        operation(source, block_size=8)
        finally:
            quantizer_module._MAX_TENSOR_ELEMENTS = original_limit

    def test_dequantizers_reject_total_decoded_elements_before_allocation(self):
        original_limit = quantizer_module._MAX_TENSOR_ELEMENTS
        quantizer_module._MAX_TENSOR_ELEMENTS = 7
        try:
            operations = (
                Quantizers.dequantize_binary,
                Quantizers.dequantize_ternary,
                Quantizers.dequantize_int4,
                Quantizers.dequantize_nf4,
            )
            packed = torch.zeros((1, 1), dtype=torch.uint8)
            scales = torch.ones((1, 1), dtype=torch.float32)
            for operation in operations:
                with self.subTest(dequantizer=operation.__name__):
                    with self.assertRaisesRegex(
                        ValueError, "decoded tensor element count"
                    ):
                        operation(packed, scales, block_size=8, original_size=8)
        finally:
            quantizer_module._MAX_TENSOR_ELEMENTS = original_limit

    def test_ternary_dequantizer_rejects_unused_packed_byte_values(self):
        packed = torch.tensor([[243]], dtype=torch.uint8)
        scales = torch.ones((1, 1), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "five base-3 digits"):
            Quantizers.dequantize_ternary(packed, scales, block_size=5, original_size=5)

    def test_quantizers_reject_padded_working_set_over_limit(self):
        original_limit = quantizer_module._MAX_TENSOR_ELEMENTS
        quantizer_module._MAX_TENSOR_ELEMENTS = 64
        try:
            operations = (
                Quantizers.quantize_binary,
                Quantizers.quantize_ternary,
                Quantizers.quantize_int4,
                Quantizers.quantize_nf4,
            )
            source = torch.zeros(60, dtype=torch.float32)
            for operation in operations:
                with self.subTest(quantizer=operation.__name__):
                    with self.assertRaisesRegex(
                        ValueError, "padded tensor element count"
                    ):
                        operation(source, block_size=40)
        finally:
            quantizer_module._MAX_TENSOR_ELEMENTS = original_limit

    def test_all_quantizers_reject_finite_float64_values_that_overflow_float32(self):
        operations = (
            ("binary", Quantizers.quantize_binary),
            ("ternary", Quantizers.quantize_ternary),
            ("int4", Quantizers.quantize_int4),
            ("nf4", Quantizers.quantize_nf4),
        )
        source = torch.tensor([torch.finfo(torch.float64).max], dtype=torch.float64)
        self.assertTrue(bool(torch.isfinite(source).all().item()))
        for name, operation in operations:
            with self.subTest(quantizer=name):
                with self.assertRaisesRegex(
                    ValueError, "representable as finite float32"
                ):
                    operation(source, block_size=8)

    def test_nf4_dequantizer_normalizes_float64_scales_to_float32_output(self):
        source = torch.tensor(
            [1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
            dtype=torch.float32,
        )
        packed, scales = Quantizers.quantize_nf4(source, block_size=8)
        restored = Quantizers.dequantize_nf4(
            packed,
            scales.to(torch.float64),
            block_size=8,
            original_size=source.numel(),
        )
        self.assertEqual(restored.dtype, torch.float32)

    def test_nf4_dequantizer_preserves_float32_output_for_float16_scales(self):
        source = torch.tensor(
            [1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75],
            dtype=torch.float32,
        )
        packed, scales = Quantizers.quantize_nf4(source, block_size=8)
        restored = Quantizers.dequantize_nf4(
            packed,
            scales.to(torch.float16),
            block_size=8,
            original_size=source.numel(),
        )
        self.assertEqual(restored.dtype, torch.float32)


    def test_all_dequantizers_reject_finite_float64_scales_that_overflow_float32(
        self,
    ):
        cases = (
            ("binary", Quantizers.dequantize_binary, 8, 8),
            ("ternary", Quantizers.dequantize_ternary, 5, 5),
            ("int4", Quantizers.dequantize_int4, 8, 2),
            ("nf4", Quantizers.dequantize_nf4, 8, 2),
        )
        oversized_scale = torch.tensor(
            [[torch.finfo(torch.float64).max]], dtype=torch.float64
        )
        self.assertTrue(bool(torch.isfinite(oversized_scale).all().item()))
        for name, operation, block_size, packing_factor in cases:
            with self.subTest(quantizer=name):
                packed = torch.zeros(
                    (1, block_size // packing_factor), dtype=torch.uint8
                )
                with self.assertRaisesRegex(
                    ValueError, "representable as finite float32"
                ):
                    operation(
                        packed, oversized_scale, block_size=block_size, original_size=1
                    )
