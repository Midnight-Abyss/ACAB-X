# ACAB-X Hyperspace Pods Distributed Bridge
# Enables sharding and asynchronous P2P weight delta synchronization.
# Interfaces with the local Hyperspace API for decentralized collaborative training.

import ipaddress
import importlib
import json
import math
import os
import re
import sys
from typing import Any, List, Tuple
from urllib.parse import urlsplit

_MAX_DELTA_BYTES = 16 * 1024 * 1024
_MAX_SCALES = 1_000_000
_MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def _validate_pod_url(value: str) -> str:
    """Accept HTTPS pod endpoints and loopback-only HTTP development endpoints."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Hyperspace pod URL must be a non-empty absolute URL")
    raw = value.strip()
    if any(ord(char) <= 0x20 or ord(char) == 0x7F for char in raw) or "\\" in raw:
        raise ValueError(
            "Hyperspace pod URL contains invalid whitespace or control characters"
        )
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Hyperspace pod URL is malformed") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Hyperspace pod URL must use HTTP or HTTPS and include a host")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "Hyperspace pod URL must not contain credentials, query or fragment"
        )
    if parsed.path not in {"", "/"}:
        raise ValueError("Hyperspace pod URL must be an origin without a path")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Hyperspace pod URL port is invalid")

    hostname = parsed.hostname.lower()
    if parsed.scheme.lower() == "http":
        try:
            loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            loopback = hostname == "localhost"
        if not loopback:
            raise ValueError(
                "Unencrypted HTTP is permitted only for loopback development endpoints"
            )

    host_for_url = f"[{hostname}]" if ":" in hostname else hostname
    authority = host_for_url + (f":{port}" if port is not None else "")
    return f"{parsed.scheme.lower()}://{authority}"


def _validate_layer_id(layer_id: int) -> None:
    if not isinstance(layer_id, int) or isinstance(layer_id, bool) or layer_id < 0:
        raise ValueError("layer_id must be a non-negative integer")


def _read_bounded_json_response(response: Any) -> Any:
    """Read a streamed JSON response without exceeding the configured byte budget."""
    try:
        headers = getattr(response, "headers", {})
        content_length = headers.get("Content-Length") if headers else None
        if content_length is not None:
            try:
                if int(content_length) > _MAX_RESPONSE_BYTES:
                    return None
            except (TypeError, ValueError):
                return None

        chunks = []
        total = 0
        iterator = getattr(response, "iter_content", None)
        if callable(iterator):
            for chunk in iterator(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_RESPONSE_BYTES:
                    return None
                chunks.append(chunk)
        else:
            body = getattr(response, "content", b"")
            if not isinstance(body, bytes) or len(body) > _MAX_RESPONSE_BYTES:
                return None
            chunks.append(body)
        return json.loads(b"".join(chunks))
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()


def _validate_scales(scales: Any) -> list[float]:
    if not isinstance(scales, (list, tuple)) or len(scales) > _MAX_SCALES:
        raise ValueError("scales must be a bounded list of finite non-negative numbers")
    validated = []
    for value in scales:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("scales must contain only finite non-negative numbers")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("scales must contain only finite non-negative numbers")
        validated.append(number)
    return validated


class HyperspaceBridge:
    """
    HyperspaceBridge manages connectivity to a Hyperspace Pod peer-to-peer node,
    allowing shards of ACAB-X quantized models to train collaboratively and sync asynchronously.
    """

    def __init__(self, pod_url: str = "http://localhost:8000", debug: bool = False):
        configured_url = os.environ.get("HYPERSPACE_POD_URL", pod_url)
        self.pod_url = _validate_pod_url(configured_url)
        self.debug = debug or os.environ.get("ACABX_DEBUG", "0") == "1"
        self.connected = False

        # Check for optional requests library, use importlib to avoid IDE lint errors.
        try:
            self.requests = importlib.import_module("requests")
        except ImportError:
            self.requests = None
            if self.debug:
                print(
                    "[ACAB-X] 'requests' module not installed. P2P sync calls are unavailable.",
                    file=sys.stderr,
                )

    def ping_pod(self) -> bool:
        """Checks if the configured Hyperspace Pod node is active without following redirects."""
        if not self.requests:
            return False
        try:
            res = self.requests.get(
                f"{self.pod_url}/health",
                timeout=3,
                allow_redirects=False,
                stream=True,
            )
            try:
                self.connected = res.status_code == 200
                return self.connected
            finally:
                close = getattr(res, "close", None)
                if callable(close):
                    close()
        except Exception:
            self.connected = False
            return False

    def sync_layer_deltas(
        self, layer_id: int, weight_deltas_packed: bytes, scales: List[float]
    ) -> bool:
        """
        Sends locally computed, quantized weight deltas to the configured pod.
        Payload dimensions are bounded before serialization and network access.
        """
        _validate_layer_id(layer_id)
        if not isinstance(weight_deltas_packed, bytes):
            raise TypeError("weight_deltas_packed must be bytes")
        if len(weight_deltas_packed) > _MAX_DELTA_BYTES:
            raise ValueError("packed weight delta payload exceeds the 16 MiB limit")
        validated_scales = _validate_scales(scales)

        if not self.connected and not self.ping_pod():
            if self.debug:
                print(f"[ACAB-X] Pod offline. Layer {layer_id} remains local.")
            return False

        payload = {
            "layer_id": layer_id,
            "scales": validated_scales,
            "weight_deltas_hex": weight_deltas_packed.hex(),
        }

        try:
            res = self.requests.post(
                f"{self.pod_url}/sync/deltas",
                json=payload,
                timeout=5,
                allow_redirects=False,
            )
            try:
                return res.status_code == 200
            finally:
                close = getattr(res, "close", None)
                if callable(close):
                    close()
        except Exception as exc:
            if self.debug:
                print(
                    f"[ACAB-X] P2P delta sync failed for layer {layer_id}: {type(exc).__name__}",
                    file=sys.stderr,
                )
            return False

    def fetch_global_layer(self, layer_id: int) -> Tuple[bytes, List[float]]:
        """Fetch a bounded, validated aggregated layer from the configured pod."""
        _validate_layer_id(layer_id)
        if not self.connected and not self.ping_pod():
            if self.debug:
                print(f"[ACAB-X] Pod offline. Using local state for layer {layer_id}.")
            return b"", []

        try:
            res = self.requests.get(
                f"{self.pod_url}/layers/{layer_id}",
                timeout=5,
                allow_redirects=False,
                stream=True,
            )
            if res.status_code != 200:
                close = getattr(res, "close", None)
                if callable(close):
                    close()
                return b"", []
            data = _read_bounded_json_response(res)
            if not isinstance(data, dict):
                return b"", []
            encoded = data.get("weight_deltas_hex")
            if (
                not isinstance(encoded, str)
                or len(encoded) > _MAX_RESPONSE_BYTES
                or len(encoded) % 2
                or (encoded and re.fullmatch(r"[0-9a-fA-F]+", encoded) is None)
            ):
                return b"", []
            scales = _validate_scales(data.get("scales"))
            return bytes.fromhex(encoded), scales
        except (TypeError, ValueError, UnicodeError, RecursionError):
            return b"", []
        except Exception as exc:
            if self.debug:
                print(
                    f"[ACAB-X] Failed fetching global layer {layer_id}: {type(exc).__name__}",
                    file=sys.stderr,
                )
        return b"", []
