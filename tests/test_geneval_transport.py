"""Check the release protocol with a synthetic scorer (no detection weights)."""
import base64
import io
from pathlib import Path
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reward_service"))
from app_geneval import create_app


class Transport(unittest.TestCase):
    def test_jpeg_and_response(self):
        def scorer(imgs, metas, strict):
            self.assertEqual(imgs[0].size, (16, 16))
            self.assertEqual(metas[0]["tag"], "single_object")
            self.assertTrue(strict)
            return [.75], [0], [1], {"single_object": [0]}, {"single_object": [1]}
        client = create_app(scorer).test_client()
        b = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(b, format="JPEG")
        response = client.post("/", json={"images": [base64.b64encode(b.getvalue()).decode()],
                                         "meta_datas": [{"tag": "single_object"}], "only_strict": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["scores"], [.75])
        self.assertEqual(response.json["strict_rewards"], [1.])

    def test_invalid_input(self):
        app = create_app(lambda *_: None)
        self.assertEqual(app.test_client().post("/", json={"images": ["invalid"],
                                                           "meta_datas": [{}]}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
