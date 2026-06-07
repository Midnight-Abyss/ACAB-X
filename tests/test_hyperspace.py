import unittest
from runtime.hyperspace_bridge import HyperspaceBridge

class TestHyperspaceBridge(unittest.TestCase):
    def test_offline_fallback(self):
        # Configure bridge to a dummy port to trigger offline fallback
        bridge = HyperspaceBridge(pod_url="http://localhost:9999", debug=False)
        
        # Should gracefully fail ping and return False instead of raising exception
        self.assertFalse(bridge.ping_pod())
        
        # Syncing deltas when offline should fallback to local caching and return False
        success = bridge.sync_layer_deltas(
            layer_id=1,
            weight_deltas_packed=b"\x01\x02\x03\x04",
            scales=[1.0, 0.5]
        )
        self.assertFalse(success)

        # Fetching global layer offline should return empty data
        data, scales = bridge.fetch_global_layer(layer_id=1)
        self.assertEqual(data, b"")
        self.assertEqual(scales, [])

if __name__ == "__main__":
    unittest.main()
