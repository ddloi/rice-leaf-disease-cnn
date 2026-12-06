"""Unit and API integration tests for RiceLeaf AI inference, Grad-CAM, and FastAPI."""

from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app import app
from rice_inference import (
    MAX_FILE_BYTES,
    ImageValidationError,
    get_predictor,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from train_local_model import safe_extract_zip  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_image_bytes(
    fmt: str, size: tuple[int, int] = (96, 96), color: tuple[int, int, int] = (46, 125, 50)
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestRiceInferenceEngine(unittest.TestCase):
    """Tests for model loading, probability invariants, Grad-CAM PNG output, and validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = get_predictor()

    def test_model_loaded_and_probabilities_sum_to_one(self) -> None:
        raw = _make_image_bytes("PNG", size=(160, 120))
        result = self.predictor.predict_bytes(raw)

        probs = [item["probability"] for item in result["probabilities"]]
        self.assertEqual(len(probs), 3)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertGreaterEqual(result["inference_ms"], 0.0)
        self.assertIn(
            result["prediction"]["class_name"],
            {"Bacterial leaf blight", "Brown spot", "Leaf smut"},
        )

    def test_gradcam_and_original_are_valid_png_bytes(self) -> None:
        raw = _make_image_bytes("JPEG", size=(200, 150))
        result = self.predictor.predict_bytes(raw)

        for key in ("original_png_base64", "gradcam_png_base64"):
            data_url = result["visuals"][key]
            self.assertTrue(data_url.startswith("data:image/png;base64,"))
            decoded = base64.b64decode(data_url.split(",", 1)[1])
            self.assertTrue(decoded.startswith(PNG_MAGIC))
            with Image.open(io.BytesIO(decoded)) as out_img:
                self.assertEqual(out_img.format, "PNG")
                self.assertEqual(out_img.size, (224, 224))

    def test_decompression_bomb_rejected(self) -> None:
        raw = _make_image_bytes("PNG", size=(32, 32))
        with patch(
            "rice_inference.Image.open",
            side_effect=Image.DecompressionBombError("Simulated bomb"),
        ):
            with self.assertRaises(ImageValidationError) as ctx:
                self.predictor.predict_bytes(raw)
        self.assertEqual(ctx.exception.status_code, 413)

    def test_zip_slip_extraction_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_zip = Path(td) / "zipslip.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../outside.txt", "malicious")
            with self.assertRaises(ValueError):
                safe_extract_zip(bad_zip, Path(td) / "dest")


class TestRiceLeafAPI(unittest.TestCase):
    """Tests for FastAPI endpoints, error statuses (400/413/415), and path security."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_get_root_health_info_and_assets(self) -> None:
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("RiceLeaf AI", root_resp.text)

        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertTrue(health_resp.json()["model_loaded"])

        info_resp = self.client.get("/api/info")
        self.assertEqual(info_resp.status_code, 200)
        info_data = info_resp.json()
        self.assertEqual(info_data["limits"]["max_file_bytes"], MAX_FILE_BYTES)
        self.assertIn("metrics", info_data)

        samples_resp = self.client.get("/api/samples")
        self.assertEqual(samples_resp.status_code, 200)
        samples_data = samples_resp.json()
        if samples_data["data_available"]:
            first_sample = samples_data["samples"][0]
            img_resp = self.client.get(first_sample["url"])
            self.assertEqual(img_resp.status_code, 200)
            self.assertGreater(len(img_resp.content), 0)

    def test_predict_accepts_png_jpeg_and_webp(self) -> None:
        for fmt, mime, ext in (
            ("PNG", "image/png", "png"),
            ("JPEG", "image/jpeg", "jpg"),
            ("WEBP", "image/webp", "webp"),
        ):
            payload = _make_image_bytes(fmt, size=(128, 128))
            resp = self.client.post(
                "/api/predict",
                files={"file": (f"leaf.{ext}", payload, mime)},
            )
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            body = resp.json()
            prob_sum = sum(p["probability"] for p in body["probabilities"])
            self.assertAlmostEqual(prob_sum, 1.0, places=6)

    def test_predict_rejects_empty_and_non_image_bytes(self) -> None:
        empty_resp = self.client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        self.assertEqual(empty_resp.status_code, 400)

        garbage_resp = self.client.post(
            "/api/predict",
            files={"file": ("fake.jpg", b"not-an-image-bytes-12345", "image/jpeg")},
        )
        self.assertEqual(garbage_resp.status_code, 400)

    def test_predict_rejects_malformed_or_wrong_json(self) -> None:
        bad_json_resp = self.client.post(
            "/api/predict",
            content=b"{malformed-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json_resp.status_code, 400)

        wrong_json_resp = self.client.post(
            "/api/predict",
            content=json.dumps({"unexpected": "payload"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(wrong_json_resp.status_code, 400)

    def test_predict_rejects_gif_and_bmp_formats(self) -> None:
        for fmt, mime, ext in (
            ("GIF", "image/gif", "gif"),
            ("BMP", "image/bmp", "bmp"),
        ):
            payload = _make_image_bytes(fmt, size=(64, 64))
            resp = self.client.post(
                "/api/predict",
                files={"file": (f"leaf.{ext}", payload, mime)},
            )
            self.assertEqual(resp.status_code, 415, msg=resp.text)

    def test_predict_rejects_oversize_bytes_dimensions_and_bomb(self) -> None:
        oversize_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * MAX_FILE_BYTES)
        oversize_resp = self.client.post(
            "/api/predict",
            files={"file": ("huge.png", oversize_payload, "image/png")},
        )
        self.assertEqual(oversize_resp.status_code, 413)

        # > 8192 px dimension limit (compressed PNG stays tiny in bytes)
        wide_png = _make_image_bytes("PNG", size=(8200, 16))
        wide_resp = self.client.post(
            "/api/predict",
            files={"file": ("wide.png", wide_png, "image/png")},
        )
        self.assertEqual(wide_resp.status_code, 413)

        # Real DecompressionBomb / > 25_000_000 pixels check
        large_px_png = _make_image_bytes("PNG", size=(5100, 5100))
        bomb_real_resp = self.client.post(
            "/api/predict",
            files={"file": ("large.png", large_px_png, "image/png")},
        )
        self.assertEqual(bomb_real_resp.status_code, 413)

        # Mocked DecompressionBombError via API endpoint
        valid_png = _make_image_bytes("PNG", size=(64, 64))
        with patch(
            "rice_inference.Image.open",
            side_effect=Image.DecompressionBombError("API bomb"),
        ):
            bomb_mock_resp = self.client.post(
                "/api/predict",
                files={"file": ("bomb.png", valid_png, "image/png")},
            )
        self.assertEqual(bomb_mock_resp.status_code, 413)

    def test_sample_image_blocks_path_traversal(self) -> None:
        traversal_queries = [
            "/api/sample-image?path=../../app.py",
            "/api/sample-image?path=models/metrics.json",
            "/api/sample-image?path=../rice_inference.py",
            "/api/sample-image?id=../../etc/passwd",
            "/api/sample-image?path=/etc/passwd",
            "/api/sample-image",
        ]
        for url in traversal_queries:
            resp = self.client.get(url)
            self.assertIn(resp.status_code, (400, 403), msg=f"{url} -> {resp.status_code}")


if __name__ == "__main__":
    unittest.main()
