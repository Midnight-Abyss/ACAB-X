import pytest

from benchmarks.reproducibility import measure_repeated, runtime_metadata


def test_measure_repeated_reports_bounded_statistics():
    calls = []
    result = measure_repeated(lambda: calls.append(1), warmup=2, repeats=5)
    assert len(calls) == 7
    assert result["samples"] == 5
    assert result["min_seconds"] <= result["median_seconds"] <= result["max_seconds"]
    assert result["stdev_seconds"] >= 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup": -1},
        {"warmup": 101},
        {"warmup": True},
        {"repeats": 1},
        {"repeats": 1001},
        {"repeats": True},
    ],
)
def test_measure_repeated_rejects_invalid_sample_configuration(kwargs):
    with pytest.raises(ValueError):
        measure_repeated(lambda: None, **kwargs)


def test_measure_repeated_runs_hooks_around_each_measured_sample():
    events = []
    measure_repeated(
        lambda: events.append("run"),
        warmup=1,
        repeats=2,
        before_sample=lambda: events.append("before"),
        after_sample=lambda: events.append("after"),
    )
    assert events == ["run", "before", "run", "after", "before", "run", "after"]


def test_runtime_metadata_is_explicit_without_torch():
    metadata = runtime_metadata()
    assert metadata["python"]
    assert metadata["platform"]
    assert metadata["machine"]
    assert metadata["torch"] is None
