import unittest
from unittest.mock import patch

from runtime.backend_selector import BackendSelector


def summary(*, cuda=False, mps=False, rust=False):
    return {
        "gpu": {
            "nvidia_cuda": cuda,
            "nvidia_devices": ["Test GPU"] if cuda else [],
            "apple_silicon": mps,
        },
        "compilers": {
            "nvcc": {"available": cuda},
            "clang": {"available": True},
            "rustc": {"available": rust, "version": "rustc test"},
        },
        "frameworks": {},
        "os": {"system": "TestOS"},
    }


class FakeDetector:
    def __init__(self, value):
        self.value = value

    def get_system_summary(self):
        return self.value


class BackendSelectorTests(unittest.TestCase):
    def selector(self, value):
        selector = BackendSelector()
        selector.detector = FakeDetector(value)
        return selector

    def test_unknown_override_is_rejected(self):
        with patch.dict("os.environ", {"ACABX_BACKEND": "pretend-gpu"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ACABX_BACKEND must be one of"):
                self.selector(summary()).select_backend()

    def test_unavailable_override_is_rejected(self):
        with patch.dict("os.environ", {"ACABX_BACKEND": "cuda"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "unavailable on this host"):
                self.selector(summary()).select_backend()

    def test_available_override_reports_its_source_and_capabilities(self):
        with patch.dict("os.environ", {"ACABX_BACKEND": "fallback-cpu"}, clear=True):
            backend, details = self.selector(summary()).select_backend()
        self.assertEqual(backend, "fallback-cpu")
        self.assertTrue(details["override"])
        self.assertEqual(details["selected_by"], "environment")
        self.assertTrue(details["capabilities"]["fallback-cpu"])

    def test_automatic_selection_prefers_detected_rust_backend(self):
        with patch.dict("os.environ", {}, clear=True):
            backend, details = self.selector(summary(rust=True)).select_backend()
        self.assertEqual(backend, "rust-cpu")
        self.assertEqual(details["selected_by"], "automatic")
        self.assertTrue(details["capabilities"]["rust-cpu"])

    def test_automatic_fallback_reports_missing_capabilities(self):
        with patch.dict("os.environ", {}, clear=True):
            backend, details = self.selector(summary()).select_backend()
        self.assertEqual(backend, "fallback-cpu")
        self.assertEqual(
            set(details["unavailable_backends"]), {"cuda", "mps", "rust-cpu"}
        )


if __name__ == "__main__":
    unittest.main()
