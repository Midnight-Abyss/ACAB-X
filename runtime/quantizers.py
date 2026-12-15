# ACAB-X Vectorized Quantization Kernels
# Implements high-performance packed quantization formats (1-bit, 2-bit, 4-bit) in PyTorch.
# Falls back to compiled Rust FFI kernels if available.

import os
import ctypes
import platform
import importlib
from typing import Tuple


_MAX_BLOCK_SIZE = 1_048_576
_MAX_TENSOR_ELEMENTS = (
    16_777_216  # Bound decoded float32 working sets to 64 MiB per tensor.
)

# Dynamically import torch to satisfy static analyzers in environments without torch installed
torch = importlib.import_module("torch")


class Quantizers:
    _rust_lib = None
    _rust_loaded = False

    @staticmethod
    def _check_ffi_status(operation: str, status: int) -> None:
        """Never expose uninitialized FFI output as a valid quantization result."""
        if status != 0:
            raise RuntimeError(f"Rust {operation} kernel failed with status {status}")

    @staticmethod
    def _validate_input(
        x: "torch.Tensor", block_size: int, packing_factor: int = 1
    ) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 1:
            raise ValueError("quantizers accept one-dimensional tensors only")
        if not torch.is_floating_point(x):
            raise TypeError("quantizer input tensor must use a floating-point dtype")
        if x.numel() == 0:
            raise ValueError("cannot quantize an empty tensor")
        if x.numel() > _MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"tensor element count must not exceed {_MAX_TENSOR_ELEMENTS}"
            )
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("input tensor must contain only finite values")
        # All native kernels consume float32 pointers. A finite float64 value
        # can overflow during the later .float() conversion and otherwise cross
        # the FFI boundary as infinity.
        if not bool(torch.isfinite(x.to(dtype=torch.float32)).all().item()):
            raise ValueError(
                "input tensor values must be representable as finite float32"
            )
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer")
        if block_size > _MAX_BLOCK_SIZE:
            raise ValueError("block_size must not exceed " + str(_MAX_BLOCK_SIZE))
        if packing_factor > 1 and block_size % packing_factor != 0:
            raise ValueError(f"block_size must be divisible by {packing_factor}")
        num_blocks = 1 + (x.numel() - 1) // block_size
        padded_elements = num_blocks * block_size
        if padded_elements > _MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"padded tensor element count must not exceed {_MAX_TENSOR_ELEMENTS}"
            )

    @staticmethod
    def _validate_packed_input(
        packed: "torch.Tensor",
        scales: "torch.Tensor",
        block_size: int,
        original_size: int,
        packing_factor: int,
    ) -> None:
        if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
            raise ValueError("packed must be a two-dimensional tensor")
        if packed.dtype != torch.uint8:
            raise ValueError("packed tensor must use torch.uint8")
        if not isinstance(scales, torch.Tensor) or scales.ndim != 2:
            raise ValueError("scales must be a two-dimensional tensor")
        if not torch.is_floating_point(scales):
            raise ValueError("scales tensor must use a floating-point dtype")
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer")
        if block_size > _MAX_BLOCK_SIZE:
            raise ValueError("block_size must not exceed " + str(_MAX_BLOCK_SIZE))
        if (
            packing_factor > 1
            and packing_factor != 5
            and block_size % packing_factor != 0
        ):
            raise ValueError(f"block_size must be divisible by {packing_factor}")
        if not isinstance(original_size, int) or isinstance(original_size, bool):
            raise ValueError("original_size must be a positive integer")
        num_blocks = packed.shape[0]
        if num_blocks <= 0:
            raise ValueError("packed tensor must contain at least one block")
        if num_blocks * block_size > _MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"decoded tensor element count must not exceed {_MAX_TENSOR_ELEMENTS}"
            )
        if packing_factor == 8:
            expected_width = block_size // 8
        elif packing_factor == 5:
            expected_width = (block_size + 4) // 5
        elif packing_factor == 2:
            expected_width = block_size // 2
        else:
            raise ValueError("unsupported packing factor")
        if packed.shape[1] != expected_width:
            raise ValueError(
                "packed tensor width does not match block_size and encoding"
            )
        if packing_factor == 5 and bool((packed > 242).any().item()):
            raise ValueError("ternary packed bytes must encode five base-3 digits")
        if scales.shape != (num_blocks, 1):
            raise ValueError("scales shape must be (number of blocks, 1)")
        capacity = num_blocks * block_size
        if original_size <= 0 or original_size > capacity:
            raise ValueError("original_size must be between 1 and packed capacity")
        if not bool(torch.isfinite(scales).all().item()) or not bool(
            (scales >= 0).all().item()
        ):
            raise ValueError("scales must contain finite, non-negative values")
        # Decoders narrow scales to float32 for reconstruction and native FFI.
        # Finite float64 values can overflow during that conversion.
        if not bool(torch.isfinite(scales.to(dtype=torch.float32)).all().item()):
            raise ValueError("scale values must be representable as finite float32")

    @classmethod
    def load_rust_backend(cls, dll_path: str):
        """Attempts to load the Rust FFI dynamic library."""
        try:
            if os.path.exists(dll_path):
                cls._rust_lib = ctypes.CDLL(dll_path)

                # Configure quantize_binary FFI signatures
                cls._rust_lib.quantize_binary.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.quantize_binary.restype = ctypes.c_int32

                cls._rust_lib.dequantize_binary.argtypes = [
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.dequantize_binary.restype = ctypes.c_int32

                # Configure quantize_ternary FFI signatures
                cls._rust_lib.quantize_ternary.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.quantize_ternary.restype = ctypes.c_int32

                cls._rust_lib.dequantize_ternary.argtypes = [
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.dequantize_ternary.restype = ctypes.c_int32

                # Configure quantize_int4 FFI signatures
                cls._rust_lib.quantize_int4.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.quantize_int4.restype = ctypes.c_int32

                cls._rust_lib.dequantize_int4.argtypes = [
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                ]
                cls._rust_lib.dequantize_int4.restype = ctypes.c_int32

                cls._rust_loaded = True
                if os.environ.get("ACABX_DEBUG") == "1":
                    print(f"[ACAB-X] Successfully loaded Rust kernels from: {dll_path}")
        except Exception as e:
            if os.environ.get("ACABX_DEBUG") == "1":
                print(f"[ACAB-X] Failed to load Rust dynamic library: {e}")
            cls._rust_loaded = False

    @classmethod
    def quantize_binary(
        cls, x: "torch.Tensor", block_size: int = 256
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Quantizes a 1D float tensor to 1-bit packed binary representation."""
        cls._validate_input(x, block_size, packing_factor=8)
        device = x.device
        x_cpu = x.cpu().contiguous().float()

        N = x_cpu.numel()
        num_blocks = (N + block_size - 1) // block_size
        pad_len = num_blocks * block_size - N
        if pad_len > 0:
            x_padded = torch.cat([x_cpu, torch.zeros(pad_len, dtype=x_cpu.dtype)])
        else:
            x_padded = x_cpu

        packed = torch.empty((num_blocks, block_size // 8), dtype=torch.uint8)
        scales = torch.empty((num_blocks, 1), dtype=torch.float32)

        if cls._rust_loaded:
            in_p = ctypes.cast(x_padded.data_ptr(), ctypes.POINTER(ctypes.c_float))
            out_data_p = ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            out_scales_p = ctypes.cast(
                scales.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            status = cls._rust_lib.quantize_binary(
                in_p, out_data_p, out_scales_p, x_padded.numel(), block_size
            )
            cls._check_ffi_status("quantize_binary", status)
        else:
            reshaped = x_padded.view(num_blocks, block_size)
            scales = torch.mean(
                torch.abs(reshaped).to(torch.float64), dim=-1, keepdim=True
            ).to(torch.float32)
            bits = (reshaped >= 0).to(torch.uint8)
            packed.zero_()
            for i in range(8):
                packed |= bits[:, i::8] << i

        return packed.to(device), scales.to(device)

    @classmethod
    def dequantize_binary(
        cls,
        packed: "torch.Tensor",
        scales: "torch.Tensor",
        block_size: int,
        original_size: int,
    ) -> "torch.Tensor":
        """Dequantizes a 1-bit packed binary representation back to floats."""
        cls._validate_packed_input(packed, scales, block_size, original_size, 8)
        device = packed.device
        packed_cpu = packed.cpu().contiguous()
        scales_cpu = scales.cpu().contiguous().float()

        num_blocks = packed_cpu.shape[0]
        unpacked = torch.empty((num_blocks, block_size), dtype=torch.float32)

        if cls._rust_loaded:
            data_p = ctypes.cast(packed_cpu.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            scales_p = ctypes.cast(
                scales_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            out_p = ctypes.cast(unpacked.data_ptr(), ctypes.POINTER(ctypes.c_float))
            status = cls._rust_lib.dequantize_binary(
                data_p, scales_p, out_p, num_blocks * block_size, block_size
            )
            cls._check_ffi_status("dequantize_binary", status)
        else:
            for i in range(8):
                bit = (packed_cpu >> i) & 1
                val = (bit.to(torch.float32) * 2.0) - 1.0
                unpacked[:, i::8] = val
            unpacked = unpacked * scales_cpu

        return unpacked.flatten()[:original_size].to(device)

    @classmethod
    def quantize_ternary(
        cls, x: "torch.Tensor", block_size: int = 256
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Quantizes a 1D float tensor to 2-bit packed ternary representation (5 values per byte)."""
        cls._validate_input(x, block_size)
        device = x.device
        x_cpu = x.cpu().contiguous().float()

        N = x_cpu.numel()
        num_blocks = (N + block_size - 1) // block_size
        pad_len = num_blocks * block_size - N
        if pad_len > 0:
            x_padded = torch.cat([x_cpu, torch.zeros(pad_len, dtype=x_cpu.dtype)])
        else:
            x_padded = x_cpu

        bytes_per_block = (block_size + 4) // 5
        packed = torch.empty((num_blocks, bytes_per_block), dtype=torch.uint8)
        scales = torch.empty((num_blocks, 1), dtype=torch.float32)

        if cls._rust_loaded:
            in_p = ctypes.cast(x_padded.data_ptr(), ctypes.POINTER(ctypes.c_float))
            out_data_p = ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            out_scales_p = ctypes.cast(
                scales.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            status = cls._rust_lib.quantize_ternary(
                in_p, out_data_p, out_scales_p, x_padded.numel(), block_size
            )
            cls._check_ffi_status("quantize_ternary", status)
        else:
            reshaped = x_padded.view(num_blocks, block_size)
            max_abs, _ = torch.max(torch.abs(reshaped), dim=-1, keepdim=True)
            scales = max_abs
            threshold = max_abs * 0.5
            ternary = torch.ones_like(reshaped, dtype=torch.uint8)
            ternary[reshaped > threshold] = 2
            ternary[reshaped < -threshold] = 0
            padded_width = bytes_per_block * 5
            if padded_width > block_size:
                ternary = torch.cat(
                    [
                        ternary,
                        torch.zeros(
                            (num_blocks, padded_width - block_size),
                            dtype=torch.uint8,
                        ),
                    ],
                    dim=1,
                )
            packed.zero_()
            for i in range(5):
                packed += ternary[:, i::5] * (3**i)

        return packed.to(device), scales.to(device)

    @classmethod
    def dequantize_ternary(
        cls,
        packed: "torch.Tensor",
        scales: "torch.Tensor",
        block_size: int,
        original_size: int,
    ) -> "torch.Tensor":
        """Dequantizes a packed ternary representation back to floats."""
        cls._validate_packed_input(packed, scales, block_size, original_size, 5)
        device = packed.device
        packed_cpu = packed.cpu().contiguous()
        scales_cpu = scales.cpu().contiguous().float()

        num_blocks = packed_cpu.shape[0]
        unpacked = torch.empty((num_blocks, block_size), dtype=torch.float32)

        if cls._rust_loaded:
            data_p = ctypes.cast(packed_cpu.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            scales_p = ctypes.cast(
                scales_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            out_p = ctypes.cast(unpacked.data_ptr(), ctypes.POINTER(ctypes.c_float))
            status = cls._rust_lib.dequantize_ternary(
                data_p, scales_p, out_p, num_blocks * block_size, block_size
            )
            cls._check_ffi_status("dequantize_ternary", status)
        else:
            bytes_per_block = packed_cpu.shape[1]
            padded = torch.empty((num_blocks, bytes_per_block * 5), dtype=torch.float32)
            val = packed_cpu.clone()
            for i in range(5):
                digit = val % 3
                val = val // 3
                padded[:, i::5] = digit.to(torch.float32) - 1.0
            unpacked = padded[:, :block_size] * scales_cpu

        return unpacked.flatten()[:original_size].to(device)

    @classmethod
    def quantize_int4(
        cls, x: "torch.Tensor", block_size: int = 64
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Quantizes a 1D float tensor to 4-bit packed representation (2 values per byte)."""
        cls._validate_input(x, block_size, packing_factor=2)
        device = x.device
        x_cpu = x.cpu().contiguous().float()

        N = x_cpu.numel()
        num_blocks = (N + block_size - 1) // block_size
        pad_len = num_blocks * block_size - N
        if pad_len > 0:
            x_padded = torch.cat([x_cpu, torch.zeros(pad_len, dtype=x_cpu.dtype)])
        else:
            x_padded = x_cpu

        bytes_per_block = block_size // 2
        packed = torch.empty((num_blocks, bytes_per_block), dtype=torch.uint8)
        scales = torch.empty((num_blocks, 1), dtype=torch.float32)

        if cls._rust_loaded:
            in_p = ctypes.cast(x_padded.data_ptr(), ctypes.POINTER(ctypes.c_float))
            out_data_p = ctypes.cast(packed.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            out_scales_p = ctypes.cast(
                scales.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            status = cls._rust_lib.quantize_int4(
                in_p, out_data_p, out_scales_p, x_padded.numel(), block_size
            )
            cls._check_ffi_status("quantize_int4", status)
        else:
            reshaped = x_padded.view(num_blocks, block_size)
            max_abs, _ = torch.max(torch.abs(reshaped), dim=-1, keepdim=True)
            scales = max_abs / 7.0
            scales[scales == 0] = 1.0
            q = torch.round(reshaped / scales).clamp(-8, 7).to(torch.int8)
            uq = (q + 8).to(torch.uint8)
            packed = uq[:, 0::2] | (uq[:, 1::2] << 4)

        return packed.to(device), scales.to(device)

    @classmethod
    def dequantize_int4(
        cls,
        packed: "torch.Tensor",
        scales: "torch.Tensor",
        block_size: int,
        original_size: int,
    ) -> "torch.Tensor":
        """Dequantizes a packed 4-bit representation back to floats."""
        cls._validate_packed_input(packed, scales, block_size, original_size, 2)
        device = packed.device
        packed_cpu = packed.cpu().contiguous()
        scales_cpu = scales.cpu().contiguous().float()

        num_blocks = packed_cpu.shape[0]
        unpacked = torch.empty((num_blocks, block_size), dtype=torch.float32)

        if cls._rust_loaded:
            data_p = ctypes.cast(packed_cpu.data_ptr(), ctypes.POINTER(ctypes.c_ubyte))
            scales_p = ctypes.cast(
                scales_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)
            )
            out_p = ctypes.cast(unpacked.data_ptr(), ctypes.POINTER(ctypes.c_float))
            status = cls._rust_lib.dequantize_int4(
                data_p, scales_p, out_p, num_blocks * block_size, block_size
            )
            cls._check_ffi_status("dequantize_int4", status)
        else:
            uq1 = packed_cpu & 0x0F
            uq2 = (packed_cpu >> 4) & 0x0F
            unpacked[:, 0::2] = uq1.to(torch.float32) - 8.0
            unpacked[:, 1::2] = uq2.to(torch.float32) - 8.0
            unpacked = unpacked * scales_cpu

        return unpacked.flatten()[:original_size].to(device)

    @staticmethod
    def quantize_nf4(
        x: "torch.Tensor", block_size: int = 64
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Quantizes a 1D float tensor to NF4 (NormalFloat 4-bit) representation."""
        Quantizers._validate_input(x, block_size, packing_factor=2)
        device = x.device
        x_cpu = x.cpu().contiguous().float()

        N = x_cpu.numel()
        num_blocks = (N + block_size - 1) // block_size
        pad_len = num_blocks * block_size - N
        if pad_len > 0:
            x_padded = torch.cat([x_cpu, torch.zeros(pad_len, dtype=x_cpu.dtype)])
        else:
            x_padded = x_cpu

        reshaped = x_padded.view(num_blocks, block_size)
        max_abs, _ = torch.max(torch.abs(reshaped), dim=-1, keepdim=True)
        scales = max_abs
        scales[scales == 0] = 1.0

        normalized = reshaped / scales

        # 16 NF4 quantization bins
        nf4_bins = torch.tensor(
            [
                -1.0,
                -0.6961917,
                -0.5154789,
                -0.3835313,
                -0.2759074,
                -0.18021025,
                -0.09176313,
                0.0,
                0.08051786,
                0.17042838,
                0.2662058,
                0.37042576,
                0.48785597,
                0.6277028,
                0.8143431,
                1.0,
            ]
        )

        # Match each element to its closest NF4 bin index
        diffs = torch.abs(normalized.unsqueeze(-1) - nf4_bins)
        indices = torch.argmin(diffs, dim=-1).to(torch.uint8)

        packed = indices[:, 0::2] | (indices[:, 1::2] << 4)
        return packed.to(device), scales.to(device)

    @staticmethod
    def dequantize_nf4(
        packed: "torch.Tensor",
        scales: "torch.Tensor",
        block_size: int,
        original_size: int,
    ) -> "torch.Tensor":
        """Dequantizes a packed NF4 representation back to floats."""
        Quantizers._validate_packed_input(packed, scales, block_size, original_size, 2)
        device = packed.device
        packed_cpu = packed.cpu().contiguous()
        # Keep the decoder output contract consistent with the other formats:
        # quantized values are reconstructed as float32 regardless of the
        # caller-provided floating-point scale dtype.
        scales_cpu = scales.cpu().contiguous().to(dtype=torch.float32)

        num_blocks = packed_cpu.shape[0]
        unpacked = torch.zeros((num_blocks, block_size), dtype=torch.float32)

        nf4_bins = torch.tensor(
            [
                -1.0,
                -0.6961917,
                -0.5154789,
                -0.3835313,
                -0.2759074,
                -0.18021025,
                -0.09176313,
                0.0,
                0.08051786,
                0.17042838,
                0.2662058,
                0.37042576,
                0.48785597,
                0.6277028,
                0.8143431,
                1.0,
            ]
        )

        idx1 = (packed_cpu & 0x0F).to(torch.long)
        idx2 = ((packed_cpu >> 4) & 0x0F).to(torch.long)

        unpacked[:, 0::2] = nf4_bins[idx1]
        unpacked[:, 1::2] = nf4_bins[idx2]

        unpacked = unpacked * scales_cpu
        return unpacked.flatten()[:original_size].to(device)


# Load Rust dynamic library if it exists in expected build path (cross-platform naming)
system_name = platform.system()
if system_name == "Windows":
    lib_filename = "acabx_kernels.dll"
elif system_name == "Darwin":
    lib_filename = "libacabx_kernels.dylib"
else:
    lib_filename = "libacabx_kernels.so"

rust_dll_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "kernels",
    "target",
    "release",
    lib_filename,
)
Quantizers.load_rust_backend(rust_dll_path)
