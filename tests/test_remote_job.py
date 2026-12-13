import pytest

from benchmarks.remote_job import create_remote_benchmark_job


def test_remote_job_pins_image_and_workload_and_bounds_execution():
    job = create_remote_benchmark_job(
        provider="modal",
        image_digest="a" * 64,
        workload=b"benchmark-manifest-v1",
        command=["python", "benchmarks/profile_engine.py"],
        timeout_seconds=600,
        output_prefix="kestrel/benchmarks/run-001",
    )
    assert job["image_digest"] == "a" * 64
    assert len(job["workload_digest"]) == 64
    assert job["timeout_seconds"] == 600
    assert job["command"][0] == "python"


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "unknown"},
        {"image_digest": "latest"},
        {"workload": b""},
        {"command": []},
        {"timeout_seconds": 0},
        {"timeout_seconds": 7201},
        {"output_prefix": "../escape"},
    ],
)
def test_remote_job_rejects_unsafe_or_unbounded_configuration(changes):
    values = {
        "provider": "runpod",
        "image_digest": "b" * 64,
        "workload": b"manifest",
        "command": ["python", "bench.py"],
        "timeout_seconds": 300,
        "output_prefix": "kestrel/output",
    }
    values.update(changes)
    with pytest.raises(ValueError):
        create_remote_benchmark_job(**values)
