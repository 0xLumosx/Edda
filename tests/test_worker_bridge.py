import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
import storage_client as storage


class WorkerBridgeTests(unittest.TestCase):
    def setUp(self):
        original = storage._bridge
        self.addCleanup(setattr, storage, "_bridge", original)
        self.origin = "https://control.example"
        self.local = "http://127.0.0.1:13880"
        self.url = self.origin + "/api/worker/datasets/mock?offset=10&len=15"
        self.public, self.direct = Mock(), Mock()
        self.session = storage._BridgeSession(self.public, self.direct, (self.origin, self.local))

    @patch.dict(os.environ, {"no_proxy": "localhost", "NO_PROXY": "localhost"})
    def test_binding_requires_explicit_node_origin_and_port(self):
        with tempfile.TemporaryDirectory(prefix="DELETABLE-worker-bridge-") as tmp:
            root = Path(tmp)
            server = "wss://control.example/ws/worker"
            cfg = root / "worker-bridge.json"
            self.assertIsNone(storage.configure_bridge(root, "train", server))
            cfg.write_text("{")
            self.assertIsNone(storage.configure_bridge(root, "train", server))
            for port in (1, 65536, "13880", "proxy.example", 13880):
                cfg.write_text(json.dumps(dict(server=server, node="train", port=port)))
                self.assertIsNone(storage.configure_bridge(root, "other", server))
                self.assertIsNone(storage.configure_bridge(root, "train", "wss://other.example/ws/worker"))
                chosen = storage.configure_bridge(root, "train", server)
                if port == 13880:
                    self.assertEqual(chosen, "ws://127.0.0.1:13880/ws/worker")
                    self.assertEqual(storage._bridge, (self.origin, self.local))
                    self.assertIn("127.0.0.1", os.environ["no_proxy"].split(","))
                else:
                    self.assertIsNone(chosen)

    def test_preserves_ranges_and_headers_without_proxy(self):
        headers = {"Authorization": "Bearer test"}
        self.session.get(self.url, headers=headers, stream=True)
        self.direct.request.assert_called_once_with(
            "GET", self.url.replace(self.origin, self.local),
            allow_redirects=False, headers=headers, stream=True)
        self.assertFalse(self.direct.trust_env)
        self.public.request.assert_not_called()
        self.session.close()
        self.direct.close.assert_called_once()
        self.public.close.assert_called_once()

    def test_other_destinations_do_not_use_tunnel(self):
        for url in (self.origin + "/api/ping", self.url.replace(".example", ".example.other")):
            self.session.get(url)
        self.direct.request.assert_not_called()
        self.assertEqual(self.public.request.call_count, 2)

    def test_unavailable_tunnel_retries_get_on_origin(self):
        self.direct.request.side_effect = ConnectionRefusedError()
        self.session.get(self.url)
        self.session.get(self.url)
        self.direct.request.assert_called_once()
        self.assertEqual(self.public.request.call_count, 2)
        self.public.request.assert_called_with("GET", self.url, allow_redirects=False)

    def test_lost_final_post_must_not_be_replayed_by_transport(self):
        url = self.origin + "/api/worker/loras/mock/upload-chunk?finalize=1"
        self.direct.request.side_effect = ConnectionResetError()
        with self.assertRaises(ConnectionResetError):
            self.session.post(url, data=b"")
        self.public.request.assert_not_called()
        status = self.origin + "/api/worker/loras/mock/upload-status"
        self.session.get(status)
        self.public.request.assert_called_once_with("GET", status, allow_redirects=False)

    def test_http_abort_is_not_a_link_error(self):
        self.direct.request.return_value.status_code = 410
        self.assertEqual(self.session.get(self.url).status_code, 410)
        self.public.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
