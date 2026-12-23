import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import requests
from registered_lora import download_registered_lora

header = json.dumps({"tensor": {"data_offsets": [0, 4], "dtype": "F32", "shape": [1]}}).encode()
data = len(header).to_bytes(8, "little") + header + bytes(4)
url = "https://example.r2.cloudflarestorage.com/file?sig=private"
descriptor = dict(id="sample", url=url, size=len(data), sha256=hashlib.sha256(data).hexdigest())


def response(code, chunks=None, location=None):
    r = MagicMock(status_code=code, headers={"Location": location})
    r.__enter__.return_value = r
    r.iter_content.return_value = [data] if chunks is None else chunks
    return r


class RetryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.get = self.enterContext(patch("requests.get"))
        self.sleep = self.enterContext(patch("registered_lora.time.sleep"))

    def run_download(self, **kwargs):
        return self.root / download_registered_lora({**descriptor, **kwargs}, self.root)

    def test_gateway_recovery_and_cache(self):
        self.get.side_effect = [response(504), response(502), response(200)]
        self.assertEqual(self.run_download().read_bytes(), data)
        self.assertEqual(self.run_download().read_bytes(), data)
        self.assertEqual(self.get.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(2), call(4)])

    def test_interruption_restarts_at_zero(self):
        def cut():
            yield data[:23]
            raise requests.exceptions.ChunkedEncodingError("private")
        self.get.side_effect = [response(200, cut()), response(200)]
        self.assertEqual(self.run_download().read_bytes(), data)

    def test_bounded_and_clean(self):
        self.get.side_effect = [response(504) for _ in range(3)]
        with self.assertRaisesRegex(ValueError, "504, r2, attempts=3"):
            self.run_download()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_fail_closed(self):
        for r in [response(403), response(404), response(200,[data[:-1]]),
                  response(200,[data[:-1]+b"x"]), response(302,location="https://example.org/")]:
            self.get.return_value = r
            with self.assertRaises(ValueError):
                self.run_download()
        self.sleep.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_hf_redirect_retry(self):
        origin = "https://twsub.s3.hf.co/ai-studio-loras/loras/library/sample.safetensors?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=example&X-Amz-Expires=3600"
        cdn = "https://cdn-lfs-us-1.hf.co/file"
        self.get.side_effect = [response(302,location=cdn), response(504), response(302,location=cdn), response(200)]
        self.assertEqual(self.run_download(url=origin).read_bytes(),data)
        self.assertEqual([c.args[0] for c in self.get.call_args_list],[origin,cdn,origin,cdn])

    def test_timeout_budget(self):
        self.get.return_value = response(504)
        with patch("registered_lora.time.monotonic",side_effect=[0,239]):
            with self.assertRaisesRegex(ValueError,"attempts=1"):
                self.run_download()
        self.sleep.assert_not_called()

