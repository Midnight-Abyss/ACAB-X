import sys
import platform
import subprocess
import shutil


def check_gpu():
    print("--- GPU Detection ---")
    # Try running nvidia-smi without importing torch
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=5
            )
            print("nvidia-smi output:")
            print(res.stdout)
            return
        except Exception as e:
            print("nvidia-smi query failed:", e)
    print("No NVIDIA GPU tools found on PATH. Executing in CPU fallback mode.")


def check_compilers():
    print("--- Compiler Detection ---")
    for cmd in ["nvcc", "cl", "gcc", "clang", "rustc", "git"]:
        path = shutil.which(cmd)
        if path:
            print(f"{cmd:6}: Available at {path}")
        else:
            print(f"{cmd:6}: Not Found")


def main():
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python version: {sys.version}")
    check_gpu()
    check_compilers()


if __name__ == "__main__":
    main()
