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
