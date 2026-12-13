# Cloud experiment map

## P0 — Benchmark integrity
- Easy: workload manifest, model/checkpoint digest and runtime metadata.
- Easy: machine-readable JSON and baseline comparison.
- Medium: opt-in Modal/RunPod job adapter with pinned image, bounded runtime and artifact checksum.
- Hard: cross-device numerical parity, accelerator memory profiling and repeatable cold/warm measurements.

## P1 — AWS model lifecycle
- Easy: package artifacts and benchmark metadata in S3.
- Medium: SageMaker Processing/Training jobs or managed endpoint for measured workloads.
- Hard: autoscaling, model registry, experiment tracking and cost/performance evaluation.

## P2 — Alternatives
Local Rust/CUDA/MPS vs Modal/RunPod/SageMaker; S3 vs R2; MLflow vs SageMaker Managed MLflow.

## Non-absolute path
Manifests and local reproducibility first. Use Modal/RunPod for short GPU bursts; SageMaker when lifecycle/governance justifies it. No always-on GPU capacity for exploratory work.

## Acceptance
Pinned artifacts, seeds, accelerator sync, cost ceiling, job timeout, JSON provenance and local fallback.