import json
import unittest
from unittest.mock import patch

import runtime.hyperspace_bridge as bridge_module
from runtime.hyperspace_bridge import HyperspaceBridge


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None, chunks=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.body = body
        self.chunks = chunks
        self.closed = False

    def iter_content(self, chunk_size=65536):
        if self.chunks is not None:
            yield from self.chunks
        elif self.body:
            yield self.body

    def close(self):
        self.closed = True


class FakeRequests:
    def __init__(self, get_response=None, post_response=None):
        self.get_response = get_response or FakeResponse()
        self.post_response = post_response or FakeResponse()
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(("get", url, kwargs))
        return self.get_response

    def post(self, url, **kwargs):
        self.calls.append(("post", url, kwargs))
        return self.post_response


class HyperspaceBridgeSecurityTests(unittest.TestCase):
    def test_rejects_unsafe_pod_origins(self):
        urls = (
            "http://remote.example:8000",
            "http://192.0.2.10:8000",
            "http://user:pass@localhost:8000",
            "https://pod.example/path",
            "https://pod.example/?token=secret",
            "https://pod.example/#fragment",
            "https://pod.example:99999",
            "https://pod.example\\\\@attacker.example",
        )
        for url in urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                HyperspaceBridge(pod_url=url)

    def test_accepts_https_remote_and_loopback_http(self):
        self.assertEqual(
            HyperspaceBridge(pod_url="https://pod.example/").pod_url,
            "https://pod.example",
        )
        self.assertEqual(
            HyperspaceBridge(pod_url="http://127.0.0.1:8000/").pod_url,
            "http://127.0.0.1:8000",
        )

    def test_health_probe_does_not_follow_redirects(self):
        response = FakeResponse(status_code=302)
        requests = FakeRequests(get_response=response)
        bridge = HyperspaceBridge()
        bridge.requests = requests

        self.assertFalse(bridge.ping_pod())
        self.assertFalse(requests.calls[0][2]["allow_redirects"])
        self.assertTrue(requests.calls[0][2]["stream"])
        self.assertTrue(response.closed)

    def test_sync_payload_is_validated_before_network_access(self):
        with patch.object(bridge_module, "_MAX_DELTA_BYTES", 4):
            requests = FakeRequests()
            bridge = HyperspaceBridge()
            bridge.requests = requests
            bridge.connected = True

            with self.assertRaisesRegex(ValueError, "layer_id"):
                bridge.sync_layer_deltas(True, b"delta", [1.0])
            with self.assertRaisesRegex(ValueError, "finite"):
                bridge.sync_layer_deltas(1, b"delta", [float("nan")])
            with self.assertRaisesRegex(ValueError, "16 MiB"):
                bridge.sync_layer_deltas(1, b"12345", [1.0])
            self.assertEqual(requests.calls, [])

    def test_sync_request_disables_redirects_and_sends_validated_data(self):
        requests = FakeRequests(post_response=FakeResponse(status_code=200))
        bridge = HyperspaceBridge()
        bridge.requests = requests
        bridge.connected = True

        self.assertTrue(bridge.sync_layer_deltas(2, b"abc", [1, 0.5]))
        method, url, options = requests.calls[0]
        self.assertEqual(method, "post")
        self.assertTrue(url.endswith("/sync/deltas"))
        self.assertFalse(options["allow_redirects"])
        self.assertEqual(options["json"]["weight_deltas_hex"], "616263")
        self.assertEqual(options["json"]["scales"], [1.0, 0.5])

    def test_fetch_validates_response_and_closes_stream(self):
        payload = json.dumps(
            {"weight_deltas_hex": "616263", "scales": [1, 0.5]}
        ).encode()
        response = FakeResponse(
            body=payload, headers={"Content-Length": str(len(payload))}
        )
        requests = FakeRequests(get_response=response)
        bridge = HyperspaceBridge()
        bridge.requests = requests
        bridge.connected = True

        self.assertEqual(bridge.fetch_global_layer(3), (b"abc", [1.0, 0.5]))
        self.assertFalse(requests.calls[0][2]["allow_redirects"])
        self.assertTrue(requests.calls[0][2]["stream"])
        self.assertTrue(response.closed)

    def test_fetch_rejects_oversized_chunked_response_and_closes_stream(self):
        with patch.object(bridge_module, "_MAX_RESPONSE_BYTES", 1024):
            response = FakeResponse(chunks=[b"x" * 1025])
            requests = FakeRequests(get_response=response)
            bridge = HyperspaceBridge()
            bridge.requests = requests
            bridge.connected = True

            self.assertEqual(bridge.fetch_global_layer(4), (b"", []))
            self.assertTrue(response.closed)

    def test_fetch_rejects_malformed_hex_and_invalid_scales(self):
        payloads = (
            {"weight_deltas_hex": "not-hex", "scales": [1.0]},
            {"weight_deltas_hex": "aa", "scales": [float("inf")]},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                response = FakeResponse(body=json.dumps(payload).encode())
                bridge = HyperspaceBridge()
                bridge.requests = FakeRequests(get_response=response)
                bridge.connected = True
                self.assertEqual(bridge.fetch_global_layer(1), (b"", []))


if __name__ == "__main__":
    unittest.main()
