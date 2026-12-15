import os
import sys
import json
from typing import Dict, Any, Tuple
from runtime.hardware_detector import HardwareDetector


class BackendSelector:
    def __init__(self, debug: bool = False):
        self.debug = debug or os.environ.get("ACABX_DEBUG", "0") == "1"
        self.detector = HardwareDetector(debug=self.debug)

    def select_backend(self) -> Tuple[str, Dict[str, Any]]:
        """
        Determines the optimal backend and returns a tuple (backend_name, details).
        Supported backends:
        - 'cuda': Native CUDA / Triton acceleration (e.g. for ASUS ROG Z13 NVIDIA GPU).
        - 'rust-cpu': High-performance compiled Rust SIMD kernels (e.g. for current target).
        - 'fallback-cpu': Pure PyTorch / Python CPU ops (if rustc/cuda are absent).
        """
        summary = self.detector.get_system_summary()
        gpu = summary["gpu"]
        compilers = summary["compilers"]

        capabilities = {
            "cuda": bool(gpu.get("nvidia_cuda")),
            "mps": bool(gpu.get("mps_available")),
            "rust-cpu": bool(compilers.get("rustc", {}).get("available")),
            "fallback-cpu": True,
        }

        # Overrides select only detected backends; they cannot manufacture a
        # capability or silently route an unavailable backend into execution.
        override = os.environ.get("ACABX_BACKEND")
        if override:
            requested = override.strip().lower()
            if requested not in capabilities:
                raise ValueError(
                    "ACABX_BACKEND must be one of: cuda, mps, rust-cpu, fallback-cpu"
                )
            if not capabilities[requested]:
                raise RuntimeError(
                    f"Requested backend '{requested}' is unavailable on this host"
                )
            if self.debug:
                print(
                    f"[ACAB-X] Override backend selected: {requested}",
                    file=sys.stderr,
                )
            return requested, {
                "override": True,
                "selected_by": "environment",
                "capabilities": capabilities,
                "details": summary,
            }

        # 1. Check for NVIDIA CUDA (ASUS ROG Z13 target)
        if capabilities["cuda"]:
            return "cuda", {
                "accelerator": "NVIDIA",
                "devices": gpu["nvidia_devices"],
                "has_compiler": compilers["nvcc"]["available"],
                "selected_by": "automatic",
                "capabilities": capabilities,
            }

        # 2. Check for Apple Silicon MPS (if applicable)
        if capabilities["mps"]:
            return "mps", {
                "accelerator": "Apple Silicon",
                "has_compiler": compilers["clang"]["available"],
                "selected_by": "automatic",
                "capabilities": capabilities,
            }

        # 3. Check if Rust compiler is available to compile high-performance CPU kernels
        if capabilities["rust-cpu"]:
            return "rust-cpu", {
                "accelerator": "CPU (Rust SIMD)",
                "rustc_version": compilers["rustc"]["version"],
                "selected_by": "automatic",
                "capabilities": capabilities,
            }

        # 4. Fallback to standard PyTorch/Python CPU
        unavailable = [
            backend
            for backend in ("cuda", "mps", "rust-cpu")
            if not capabilities[backend]
        ]
        return "fallback-cpu", {
            "accelerator": "CPU (PyTorch Fallback)",
            "reason": "No supported accelerator backend is available",
            "unavailable_backends": unavailable,
            "selected_by": "automatic",
            "capabilities": capabilities,
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ACAB-X Backend Selector CLI")
    parser.add_argument("--debug", action="store_true", help="Enable debug logs")
    args = parser.parse_args()

    selector = BackendSelector(debug=args.debug)
    backend, info = selector.select_backend()

    print("=== ACAB-X BACKEND SELECTOR ===")
    print(f"Selected Backend: {backend.upper()}")
    print("Details:")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
