import os
import sys
import platform
import subprocess
import shutil
import json
import importlib
from typing import Dict, Any, List


class HardwareDetector:
    def __init__(self, debug: bool = False):
        self.debug = debug or os.environ.get("ACABX_DEBUG", "0") == "1"

    def detect_os(self) -> Dict[str, str]:
        return {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "version": platform.version(),
        }

    def detect_compilers(self) -> Dict[str, Dict[str, Any]]:
        compilers = ["nvcc", "cl", "g++", "clang", "rustc", "git"]
        result = {}
        for comp in compilers:
            path = shutil.which(comp)
            available = path is not None
            version = "Unknown"
            if available:
                try:
                    # cl requires different version flag, check without version flag first
                    if comp == "cl":
                        res = subprocess.run(
                            [comp], capture_output=True, text=True, timeout=2
                        )
                        # cl prints version in stderr
                        for line in res.stderr.splitlines():
                            if "Microsoft" in line:
                                version = line.strip()
                                break
                    else:
                        res = subprocess.run(
                            [comp, "--version"],
                            capture_output=True,
                            text=True,
                            timeout=2,
                        )
                        if res.returncode == 0 and res.stdout:
                            version = res.stdout.splitlines()[0].strip()
                except Exception as e:
                    if self.debug:
                        print(
                            f"Error checking compiler {comp} version: {e}",
                            file=sys.stderr,
                        )
            result[comp] = {"available": available, "path": path, "version": version}
        return result

    def detect_gpus(self) -> Dict[str, Any]:
        gpu_info = {
            "nvidia_cuda": False,
            "nvidia_hardware_detected": False,
            "mps_available": False,
            "nvidia_device_count": 0,
            "nvidia_devices": [],
            "apple_silicon": False,
            "intel_xe": False,
            "rocm": False,
            "providers": [],
        }

        # Check for PyTorch CUDA
        try:
            torch = importlib.import_module("torch")
            if torch.cuda.is_available():
                gpu_info["nvidia_cuda"] = True
                gpu_info["nvidia_hardware_detected"] = True
                gpu_info["nvidia_device_count"] = torch.cuda.device_count()
                gpu_info["nvidia_devices"] = [
                    torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())
                ]
                gpu_info["providers"].append("NVIDIA (PyTorch)")

            # Apple Silicon MPS Check
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                gpu_info["apple_silicon"] = True
                gpu_info["mps_available"] = True
                gpu_info["providers"].append("Apple Silicon MPS")
        except ImportError:
            if self.debug:
                print(
                    "PyTorch not installed, checking hardware commands directly",
                    file=sys.stderr,
                )

        # Check via nvidia-smi if torch not installed/available
        if not gpu_info["nvidia_hardware_detected"] and shutil.which("nvidia-smi"):
            try:
                res = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res.returncode == 0:
                    gpu_info["nvidia_hardware_detected"] = True
                    devices = [
                        line.strip() for line in res.stdout.splitlines() if line.strip()
                    ]
                    gpu_info["nvidia_devices"] = devices
                    gpu_info["nvidia_device_count"] = len(devices)
                    gpu_info["providers"].append("NVIDIA (nvidia-smi)")
            except Exception as e:
                if self.debug:
                    print(f"nvidia-smi query failed: {e}", file=sys.stderr)

        # Check for Apple Silicon using sysctl on macOS
        if platform.system() == "Darwin":
            try:
                res = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                )
                if "Apple" in res.stdout:
                    gpu_info["apple_silicon"] = True
                    gpu_info["providers"].append("Apple Silicon CPU (MPS not verified)")
            except Exception:
                pass

        # Check for ROCm/HIP (AMD) via hipinfo/rocminfo
        if shutil.which("rocminfo") or shutil.which("hipinfo"):
            gpu_info["rocm"] = True
            gpu_info["providers"].append("AMD ROCm")

        return gpu_info

    def detect_frameworks(self) -> Dict[str, Dict[str, Any]]:
        frameworks = ["torch", "jax", "mlx", "tensorflow"]
        result = {}
        for fw in frameworks:
            try:
                mod = __import__(fw)
                version = getattr(mod, "__version__", "Installed")
                result[fw] = {"installed": True, "version": version}
            except ImportError:
                result[fw] = {"installed": False, "version": None}
        return result

    def get_system_summary(self) -> Dict[str, Any]:
        return {
            "os": self.detect_os(),
            "compilers": self.detect_compilers(),
            "gpu": self.detect_gpus(),
            "frameworks": self.detect_frameworks(),
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ACAB-X Hardware Detector CLI")
    parser.add_argument(
        "--json", action="store_true", help="Output results in JSON format"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable verbose debug logs"
    )
    args = parser.parse_args()

    detector = HardwareDetector(debug=args.debug)
    summary = detector.get_system_summary()

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("=== ACAB-X HARDWARE & ENVIRONMENT REPORT ===")
        print(
            f"OS: {summary['os']['system']} {summary['os']['release']} ({summary['os']['machine']})"
        )
        print("\n--- Compilers & Tools ---")
        for comp, info in summary["compilers"].items():
            status = "AVAILABLE" if info["available"] else "NOT FOUND"
            print(f"  {comp:8}: {status} ({info['version']})")

        print("\n--- GPU & Accelerators ---")
        gpu = summary["gpu"]
        print(f"  CUDA Available     : {gpu['nvidia_cuda']}")
        print(f"  NVIDIA Hardware    : {gpu['nvidia_hardware_detected']}")
        print(f"  CUDA Device Count  : {gpu['nvidia_device_count']}")
        if gpu["nvidia_devices"]:
            print(f"  Devices            : {', '.join(gpu['nvidia_devices'])}")
        print(f"  Apple Silicon      : {gpu['apple_silicon']}")
        print(f"  MPS Runtime Ready  : {gpu['mps_available']}")
        print(f"  AMD ROCm           : {gpu['rocm']}")
        print(
            f"  Detected Providers : {', '.join(gpu['providers']) if gpu['providers'] else 'None (CPU-only)'}"
        )

        print("\n--- ML Frameworks ---")
        for fw, info in summary["frameworks"].items():
            status = (
                f"Installed ({info['version']})"
                if info["installed"]
                else "Not Installed"
            )
            print(f"  {fw:12}: {status}")


if __name__ == "__main__":
    main()
