# ACAB-X Hyperspace Pods Distributed Bridge
# Enables sharding and asynchronous P2P weight delta synchronization.
# Interfaces with the local Hyperspace API for decentralized collaborative training.

import os
import sys
import json
import importlib
from typing import Dict, Any, List, Tuple


class HyperspaceBridge:
    """
    HyperspaceBridge manages connectivity to a Hyperspace Pod peer-to-peer node,
    allowing shards of ACAB-X quantized models to train collaboratively and sync asynchronously.
    """

    def __init__(self, pod_url: str = "http://localhost:8000", debug: bool = False):
        self.pod_url = os.environ.get("HYPERSPACE_POD_URL", pod_url)
        self.debug = debug or os.environ.get("ACABX_DEBUG", "0") == "1"
        self.connected = False

        # Check for optional requests library, use importlib to avoid IDE lint errors
        try:
            self.requests = importlib.import_module("requests")
        except ImportError:
            self.requests = None
            if self.debug:
                print(
                    "[ACAB-X] 'requests' module not installed. P2P sync calls will run in dry-run mode.",
                    file=sys.stderr,
                )

    def ping_pod(self) -> bool:
        """Checks if the local Hyperspace Pod node is active."""
        if not self.requests:
            return False
        try:
            res = self.requests.get(f"{self.pod_url}/health", timeout=3)
            self.connected = res.status_code == 200
            return self.connected
        except Exception:
            self.connected = False
            return False

    def sync_layer_deltas(
        self, layer_id: int, weight_deltas_packed: bytes, scales: List[float]
    ) -> bool:
        """
        Sends locally computed, quantized weight deltas to other nodes in the Hyperspace Pod cluster.
        Uses DiLoCo/SparseLoCo style asynchronous aggregation.
        """
        if not self.connected and not self.ping_pod():
            if self.debug:
                print(f"[ACAB-X] Pod offline. Cached layer {layer_id} updates locally.")
            return False

        payload = {
            "layer_id": layer_id,
            "scales": scales,
            "weight_deltas_hex": weight_deltas_packed.hex(),
        }

        try:
            res = self.requests.post(
                f"{self.pod_url}/sync/deltas", json=payload, timeout=5
            )
            return res.status_code == 200
        except Exception as e:
            if self.debug:
                print(
                    f"[ACAB-X] P2P delta sync failed for layer {layer_id}: {e}",
                    file=sys.stderr,
                )
            return False

    def fetch_global_layer(self, layer_id: int) -> Tuple[bytes, List[float]]:
        """
        Fetches the aggregated global layer state from the Hyperspace Pod mesh.
        """
        if not self.connected and not self.ping_pod():
            if self.debug:
                print(f"[ACAB-X] Pod offline. Using local state for layer {layer_id}.")
            return b"", []

        try:
            res = self.requests.get(f"{self.pod_url}/layers/{layer_id}", timeout=5)
            if res.status_code == 200:
                data = res.json()
                return bytes.fromhex(data["weight_deltas_hex"]), data["scales"]
        except Exception as e:
            if self.debug:
                print(
                    f"[ACAB-X] Failed fetching global layer {layer_id}: {e}",
                    file=sys.stderr,
                )
        return b"", []
