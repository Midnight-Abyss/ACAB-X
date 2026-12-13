"""Validated manifests for optional remote benchmark execution.

This module prepares jobs for Modal/RunPod/SageMaker adapters; it does not
provision resources or submit workloads.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROVIDERS = {"modal", "runpod", "sagemaker"}


@dataclass(frozen=True)
class RemoteBenchmarkJob:
    provider: str
    image_digest: str
    workload_digest: str
    command: tuple[str, ...]
    timeout_seconds: int
    output_prefix: str


def create_remote_benchmark_job(
    *,
    provider: str,
    image_digest: str,
    workload: bytes,
    command: list[str] | tuple[str, ...],
    timeout_seconds: int,
    output_prefix: str,
) -> dict:
    if provider not in _PROVIDERS:
        raise ValueError("Unsupported remote benchmark provider")
    if not isinstance(image_digest, str) or not _SHA256.fullmatch(image_digest):
        raise ValueError("A pinned SHA-256 image digest is required")
    if not isinstance(workload, bytes) or not workload:
        raise ValueError("A non-empty workload manifest is required")
    if (
        not isinstance(command, (list, tuple))
        or not command
        or any(
            not isinstance(part, str) or not part or len(part) > 256 for part in command
        )
    ):
        raise ValueError("Command must be a non-empty argument vector")
    if (
        not isinstance(timeout_seconds, int)
        or isinstance(timeout_seconds, bool)
        or not 1 <= timeout_seconds <= 7200
    ):
        raise ValueError("Remote benchmark timeout must be between 1 and 7200 seconds")
    if (
        not isinstance(output_prefix, str)
        or not output_prefix
        or output_prefix.startswith("/")
        or ".." in output_prefix.split("/")
    ):
        raise ValueError("Output prefix must be a safe relative path")
    job = RemoteBenchmarkJob(
        provider=provider,
        image_digest=image_digest,
        workload_digest=hashlib.sha256(workload).hexdigest(),
        command=tuple(command),
        timeout_seconds=timeout_seconds,
        output_prefix=output_prefix,
    )
    return asdict(job) | {"command": list(job.command)}
