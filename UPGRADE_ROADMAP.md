# ACAB-X Upgrade Roadmap

## Objective
Validate quantization and local-learning claims on reproducible workloads before expanding hardware and cluster support.

## Priority map (each tier ordered easiest → hardest)

### P0 — Numerical correctness
1. Validate tensor dimensionality, non-empty inputs and packing-aligned block sizes. **Implemented.**
2. Fix ternary packing/depacking for the default block size when groups of five cross block boundaries. **Implemented and covered by tests.**
3. Keep CPU fallback and Rust FFI outputs equivalent under deterministic fixtures.
4. Reject unsupported layouts and invalid shapes rather than returning corrupted tensors. **Implemented for all binary, ternary, INT4 and NF4 dequantizers: validate packed width, scale shape/type/finiteness, block size and original output size before native FFI or CPU decoding.**

### P1 — Measurement
1. Add property-based round-trip tests over odd tensor lengths and block sizes. **Implemented:** deterministic parameterized coverage now exercises binary, ternary, INT4 and NF4 quantize/dequantize paths across short and irregular input lengths and valid packing block sizes.
2. Benchmark quantization error, throughput and peak memory against FP16/FP32 baselines.
3. Measure optimizer-state bytes on real parameter tensors.
4. Validate cellular learning quality against standard backpropagation baselines; detached activations alone do not prove end-to-end O(1) memory or equivalent learning quality.

### P2 — Hardware backends
1. Add explicit backend capability reporting and fallback reasons.
2. Add CPU architecture-specific SIMD tests.
3. Add CUDA/Triton kernels with numerical parity tests.
4. Add Windows/macOS build matrices and ABI compatibility checks.

### P3 — Distributed training
1. Add authenticated peer identity and signed update envelopes.
2. Add bounded, replay-protected asynchronous synchronization.
3. Add Byzantine/malicious update filtering and reproducible distributed benchmarks.

## Non-linear implementation workflow
Fix correctness bugs first, then benchmark the same test vectors across backends. Keep hardware-specific work independent so a missing accelerator never blocks CPU correctness.

## Exit criteria
Every quantizer has shape/property tests, backend parity is measured, memory claims are benchmarked rather than inferred, and distributed updates are authenticated and bounded.


## Implementation update — 2026-12-13

### Quantizer input integrity
- Reject NaN and positive/negative infinity in input tensors before any quantization backend is called.

This slice is committed to `main`. CI and regression-test status are tracked in the implementation batch report; unresolved higher-priority roadmap items remain open.


## Implementation update — 2026-12-13 (Rust FFI status integrity)

- Every Rust binary, ternary and INT4 quantize/dequantize call now checks the native `int32` return status.
- Non-zero native status raises an explicit `RuntimeError`; uninitialized or incomplete output buffers are never returned as successful quantization results.
- Added mocked-FFI regression coverage for all six native entry points. Python fallback behavior remains unchanged when the native backend is not loaded.


## Implementation update — 2026-12-13 (backend override integrity)

- `ACABX_BACKEND` overrides are normalized and restricted to the supported backend identifiers.
- Overrides now fail closed when the requested CUDA, MPS or Rust CPU capability is not detected; an override can no longer manufacture an unavailable backend.
- Automatic and explicit selections report the detected capability map and selection source. CPU fallback reports which accelerated backends were unavailable.
- Added deterministic tests for invalid overrides, unavailable capabilities, valid fallback overrides and automatic selection.


## Implementation update — 2026-12-13 (native/CPU parity gate)

- Added deterministic cross-backend fixtures for binary, ternary, and INT4 quantization.
- When the compiled Rust backend is available, CI compares packed bytes exactly and scales/reconstructed tensors within tight tolerances against the Python CPU reference.
- Environments without the native library skip only this parity gate; the CPU correctness suite remains mandatory. NF4 remains CPU-only and is not represented as Rust-backed.


## Remaining release phases — 2026-12-14

- **P0 — Backend correctness:** expand numerical parity tests across CUDA, MPS, Rust CPU and fallback CPU, including dtype, shape, NaN/Inf, empty and non-contiguous inputs.
- **P1 — Reproducibility:** pin compiler/toolchain and hardware metadata; run deterministic benchmarks with warm-up, repeated samples, memory peaks and correctness gates.
- **P2 — Portability:** add CI coverage on Windows, Linux and macOS with explicit unavailable-capability reporting.
- **P3 — Performance claims:** publish measured results only; current quantization and throughput figures must remain labeled as implementation targets or measured results with reproducible commands.


## Implementation update — 2026-12-14 (reproducible benchmark primitives)

- Added warm-up plus repeated-sample measurement with min/median/mean/max/standard deviation, bounded configuration validation, optional per-sample synchronization hooks, and Python/platform/CPU/runtime metadata.
- Added tests for statistics, hooks and invalid configurations. Existing performance figures are not retroactively reclassified as reproducible results; the profiling suite still needs to adopt these helpers and publish workload/hardware metadata with every result.


## Implementation update — 2026-12-14 (benchmark suite adoption)

- The quantization profiling suite now uses bounded warm-up and repeated-sample measurements and reports min/median/max latency plus runtime metadata (Python, platform, machine, processor, PyTorch and accelerator runtime).
- Compression ratios and analytical model-memory estimates remain separately labeled; projections are no longer presented as benchmark measurements. This run is CPU-input by default; accelerator synchronization and memory-peak profiling still require explicit workload/device adoption.


## Cloud experimentation plan — 2026-12-14

A project-specific alternatives matrix and prioritized, non-linear implementation path is maintained in [docs/EXPERIMENTAL_ALTERNATIVES.md](docs/EXPERIMENTAL_ALTERNATIVES.md). The plan separates low-risk local contract work, opt-in cloud prototypes, and production-only validation. No paid AWS resources or external provider accounts were provisioned as part of this planning commit. Local/offline behavior remains the baseline; provider migrations require parity tests and explicit operational approval.


## Cloud experiment implementation — 2026-12-14

- Added a bounded remote benchmark job manifest for Modal, RunPod or SageMaker. It pins the image digest, hashes workload input, validates argv and caps runtime; it prepares metadata only and does not launch paid compute.


## Implementation update — 2026-12-14 (non-contiguous and accelerator device contracts)

- Added a regression proving non-contiguous CPU tensor views quantize identically to their contiguous copies.
- Added conditional CUDA/MPS device-preservation tests. They skip explicitly when no accelerator is present; the standard CPU CI run does not claim accelerator validation.
- Full numerical parity across CUDA/MPS/Rust remains a separate hardware-backed release gate.


## Implementation update — 2026-12-15 (accelerator runtime qualification)

- Hardware discovery now distinguishes NVIDIA device presence from a PyTorch CUDA runtime that is actually available. `nvidia-smi` alone no longer marks CUDA execution as ready.
- Apple Silicon CPU identification is separate from PyTorch MPS availability. Backend selection now requires the explicit `mps_available` runtime capability rather than the presence of Apple Silicon hardware alone.
- Added backend-selection regressions for NVIDIA hardware without CUDA runtime and Apple Silicon without MPS runtime.
- This prevents false-positive accelerator selection. It does not establish numerical parity or performance on physical CUDA/MPS devices; hardware-backed qualification remains outstanding.


## Implementation update — 2026-12-15 (quantizer input contract matrix)

- Expanded CPU regression coverage across binary, ternary, INT4 and NF4 entrypoints for empty tensors, NaN, positive/negative infinity, boolean block sizes and non-positive block sizes.
- This verifies that every public quantizer enforces the shared input contract before computation. It does not replace native Rust parity or physical CUDA/MPS qualification, which remain hardware/runtime-dependent release gates.

## Implementation update — 2026-12-15 (bounded quantizer block sizes)

- Added a shared maximum block size of 1,048,576 elements to quantization and dequantization input validation.
- Rejects pathological block-size requests before padding allocations or packed-buffer decoding, including boolean and non-positive values already covered by the shared contract.
- Added CPU regressions across binary, ternary, INT4 and NF4 entrypoints proving an excessive block size is rejected before allocation.
- This bounds per-block padding/decoding dimensions; it does not impose a total tensor-memory budget or guarantee that arbitrarily large input tensors are safe.


## Validation update — 2026-12-15 (dequantizer metadata adversarial tests)

- Expanded the quantizer input-validation suite across binary, ternary, INT4, and NF4 dequantizers.
- Regression cases now cover malformed packed rank/dtype, mismatched scale shape, negative and non-finite scales, and original-size values exceeding packed capacity.
- These tests exercise validation before decoding. They do not impose a total tensor-memory ceiling; aggregate allocation limits remain a separate design decision because legitimate model tensors can be substantially larger than a single block.


## Implementation update — 2026-12-15 (aggregate quantizer working-set bounds)

- Added a total tensor-element ceiling in addition to the per-block ceiling. Quantization rejects oversized source tensors before scanning/copying; dequantization rejects packed metadata whose decoded capacity would exceed the configured bound before allocating output tensors.
- Added regression coverage across binary, ternary, INT4, and NF4 paths.
- The current ceiling is 16,777,216 elements (64 MiB for one float32 tensor). Peak process memory can be higher because algorithms create intermediate tensors; this is a per-tensor logical bound, not a process-wide memory quota.


## Implementation refinement — 2026-12-15 (ternary packed-byte canonicality)

- Ternary encoding stores five base-3 digits in one byte, so only values 0 through 242 are canonical. Dequantization now rejects unused byte values 243 through 255 rather than silently interpreting them as a truncated digit sequence.
- Added a malformed-byte regression. This complements the aggregate tensor-element bound and metadata validation.


## Implementation update — 2026-12-15 (Rust quantizer FFI boundary validation)

- All exported Rust quantize/dequantize entrypoints now reject zero, oversized, overflowing or packing-incompatible dimensions before constructing raw slices. The shared layout validator bounds both source and padded tensor elements, and f32 pointers are checked for alignment.
- Removed an unnecessary mutable Rust slice cast over the caller's read-only INT4 scale buffer.
- Python quantizers now enforce the same padded-working-set ceiling before allocation, keeping CPU and Rust backend contracts aligned.
- Added Rust FFI boundary tests using extreme dimensions and Python regressions for padding that would exceed the configured working-set ceiling.
- FFI callers must still supply valid, correctly sized allocations for each pointer; raw C ABI pointers do not carry allocation lengths, so this validation cannot prove caller buffer capacity or provenance.


## FFI validation follow-up — numeric and packed-value contracts

- Rust quantizers now reject non-finite source values before writing outputs; dequantizers reject non-finite or negative scales. The ternary decoder rejects packed bytes above 242, matching the five-base-3-digit canonical range already enforced by the Python wrapper.
- Added Rust unit tests for NaN/Inf input, invalid scales and noncanonical ternary bytes.
- These checks validate numeric representation at the ABI boundary; they still cannot verify the actual allocation lengths behind raw pointers supplied by an external caller.


## CI efficiency update — 2026-12-15 (CPU-only test dependency)

- The unit-test workflow now installs PyTorch from the official CPU wheel index and installs general dependencies separately from PyPI. CI does not exercise CUDA kernels on its CPU-only runner, so downloading CUDA runtime packages was unnecessary overhead.
- Conditional CUDA/MPS tests remain capability-gated and explicitly skipped when hardware is unavailable; this change does not claim accelerator qualification.


## Validation update — 2026-12-15 (quantizer FFI representability)

- Added a cross-quantizer regression proving that finite float64 inputs outside the finite float32 range are rejected by binary, ternary, INT4, and NF4 entry points before native-kernel conversion.
- This specifically exercises the Python-to-native float32 boundary; it does not substitute for hardware-backed CUDA/MPS qualification or randomized differential parity testing.


## Validation update — 2026-12-15 (expanded Rust/Python differential matrix)

- Expanded native-versus-reference comparisons across eight deterministic seeds, five tensor lengths (including partial final blocks), and the binary, ternary and INT4 native formats.
- The matrix compares packed bytes exactly, scales within a tight numeric tolerance, and reconstructed outputs within the same tolerance. It includes signed zero and small-magnitude values.
- NF4 remains Python-only in the current native differential suite because no Rust NF4 entrypoint is exposed. This test matrix is not randomized fuzzing, accelerator qualification or proof of training-level numerical stability.
- README claims have been narrowed to the quantization/runtime behavior currently represented by code and CI; historical model-scale, constant-activation-memory and distributed-training projections are not validated capabilities.


## Implementation update — 2026-12-15 (NF4 decoder dtype parity)

- NF4 dequantization now converts caller-supplied scales to contiguous float32 before reconstruction, matching binary, ternary and INT4 decoder output contracts.
- Previously, float16/float64 scale tensors could promote the reconstructed NF4 output to a different dtype despite the decoder allocating float32 working storage.
- Added regressions for float16 and float64 scale metadata. This is dtype-contract consistency, not a change to NF4 quantization bins or native-kernel support.
