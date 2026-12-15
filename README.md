# Kestrel

Kestrel (package: `acab-x`) is an experimental Python/Rust quantization and training-runtime research project. The currently validated engineering focus is the correctness and resource safety of its binary, ternary, INT4 and NF4 quantization paths.

## Current implementation

- PyTorch-based quantization and dequantization APIs with packed representations and per-block scales.
- Optional Rust C-ABI kernels built from `kernels/Cargo.toml`; Python implementations provide the reference/fallback path.
- Input validation for tensor rank and dtype, finite values, block dimensions, packed metadata, canonical ternary bytes, and bounded tensor/padded working-set sizes.
- CPU test coverage for Python and Rust paths, with CUDA/MPS-specific tests skipped when the runner has no supported accelerator.
- Reproducible profiling helpers that record runtime metadata and report measured samples separately from analytical memory estimates.

## Important scope and limitations

This repository is an experimental quantization/runtime codebase, not a validated end-to-end large-language-model training system. The presence of optimizer, model-configuration, RoPE, or distributed-compute modules does not establish that 7B–120B model training, constant activation memory, P2P training, CUDA/Triton execution, or consumer-device performance targets have been demonstrated.

Quantization bit-width describes the packed representation, not total training memory. Actual memory use includes scales, metadata, padding, temporary tensors, optimizer state, activations, model/runtime overhead and allocator behavior. The configured element ceiling is a per-tensor logical bound; peak process memory can be higher.

Rust FFI validation checks dimensions, pointer nullness/alignment and numeric constraints, but raw C pointers do not carry allocation lengths. Callers must still provide valid buffers of the required size. Hardware-specific CUDA/MPS qualification and broad randomized differential parity remain open.

## Requirements

- Python 3.9 or newer
- PyTorch (the CI workflow currently uses Python 3.11 and a CPU-only PyTorch wheel)
- Rust stable toolchain with Cargo for native kernel builds

## Install and test

```bash
python -m pip install -e .
python -m pip install requests
cargo fmt --manifest-path kernels/Cargo.toml -- --check
cargo build --manifest-path kernels/Cargo.toml --release
python -m unittest discover tests/
```

For formatting validation:

```bash
python -m pip install ruff
ruff format --check .
```

The CI workflow runs Rust formatting, Ruff formatting, a release build of the Rust kernels, and Python unit tests on a CPU runner. A green CI run does not qualify CUDA/MPS hardware or prove end-to-end model-training performance.

## Benchmarking

Run:

```bash
python benchmarks/profile_engine.py
```

Record the generated runtime metadata and use repeated measurements on the target hardware. Treat analytical model-memory projections and historical speedup claims as estimates until reproduced with a documented workload and measurement environment.

## Roadmap

See [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md) for prioritized engineering gaps and release gates.
