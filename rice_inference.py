"""PyTorch MobileNetV2 inference, upload validation, and real Grad-CAM engine."""

from __future__ import annotations

import base64
import io
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.models import mobilenet_v2

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "mobilenetv2_rice_leaf.pt"
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

DISEASE_METADATA: dict[str, dict[str, str]] = {
    "Bacterial leaf blight": {
        "label_vi": "Bệnh Bạc Lá",
        "pathogen": "Xanthomonas oryzae pv. oryzae",
        "symptoms": (
            "Vết bệnh thường khởi phát từ mép hoặc chóp lá dạng sọc thấm nước, "
            "sau chuyển màu vàng cam đến trắng xám và khô cháy dọc bìa lá với ranh giới gợn sóng."
        ),
        "recommendation": (
            "Hạn chế bón thừa đạm (N), điều tiết nước hợp lý và rút nước phơi ruộng tạm thời "
            "khi bệnh mới xuất hiện; dọn sạch tàn dư rơm rạ và ưu tiên giống kháng bệnh ở vụ sau."
        ),
    },
    "Brown spot": {
        "label_vi": "Bệnh Đốm Nâu",
        "pathogen": "Bipolaris oryzae",
        "symptoms": (
            "Đốm hình bầu dục hoặc tròn màu nâu sẫm đến nâu đỏ rải rác trên phiến lá, "
            "tâm vết bệnh có thể xám nhạt và đôi khi có quầng vàng bao quanh."
        ),
        "recommendation": (
            "Bổ sung dinh dưỡng cân đối (đặc biệt Kali và Silic), cải tạo đất thiếu dinh dưỡng "
            "hoặc khô hạn, xử lý hạt giống sạch trước khi gieo và giữ mực nước ổn định."
        ),
    },
    "Leaf smut": {
        "label_vi": "Bệnh Đốm Than",
        "pathogen": "Entyloma oryzae",
        "symptoms": (
            "Xuất hiện các chấm nhỏ màu đen sẫm hơi nổi dọc theo gân lá ở cả hai mặt lá, "
            "thường có quầng vàng nhạt xung quanh khi vết bệnh phát triển."
        ),
        "recommendation": (
            "Duy trì mật độ sạ cấy hợp lý để ruộng thông thoáng, tránh bón thừa đạm "
            "và thu gom vệ sinh tàn dư lá bệnh sau thu hoạch để giảm nguồn bào tử."
        ),
    },
}

# Smooth 5-stop colormap (deep blue -> cyan -> green-yellow -> amber -> crimson)
_COLORMAP_STOPS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
_COLORMAP_RGB = np.array(
    [
        [16, 36, 128],
        [0, 185, 235],
        [110, 230, 95],
        [255, 175, 10],
        [225, 30, 30],
    ],
    dtype=np.float32,
)


class ImageValidationError(ValueError):
    """Validation error carrying an explicit HTTP status code for API responses."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedImage:
    rgb_image: Image.Image
    original_width: int
    original_height: int
    image_format: str
    byte_size: int


def validate_and_load_image(raw_bytes: bytes) -> ValidatedImage:
    """Validate uploaded image bytes against size, format, dimension, and bomb limits."""
    if not raw_bytes:
        raise ImageValidationError("Tệp ảnh tải lên bị rỗng.", status_code=400)

    byte_size = len(raw_bytes)
    if byte_size > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"Dung lượng ảnh ({byte_size / (1024 * 1024):.2f} MB) vượt quá giới hạn 15 MB.",
            status_code=413,
        )

    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                img = Image.open(io.BytesIO(raw_bytes))
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageValidationError(
                "Ảnh vượt quá giới hạn giải nén an toàn (DecompressionBomb).",
                status_code=413,
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise ImageValidationError(
                "Dữ liệu không phải tệp ảnh hợp lệ hoặc tệp bị hỏng.",
                status_code=400,
            ) from exc

        with img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Định dạng '{img_format or 'UNKNOWN'}' không được hỗ trợ. "
                    "Vui lòng dùng JPEG, PNG hoặc WEBP.",
                    status_code=415,
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Kích thước ảnh không hợp lệ.", status_code=400)

            if (
                width > MAX_IMAGE_DIMENSION
                or height > MAX_IMAGE_DIMENSION
                or (width * height) > MAX_IMAGE_PIXELS
            ):
                raise ImageValidationError(
                    f"Kích thước ảnh ({width}x{height}) vượt quá giới hạn "
                    f"{MAX_IMAGE_DIMENSION}px hoặc {MAX_IMAGE_PIXELS:,} điểm ảnh.",
                    status_code=413,
                )

            try:
                rgb_image = ImageOps.exif_transpose(img).convert("RGB")
            except Image.DecompressionBombError as exc:
                raise ImageValidationError(
                    "Ảnh vượt quá giới hạn giải nén an toàn (DecompressionBomb).",
                    status_code=413,
                ) from exc
            except (OSError, ValueError, SyntaxError) as exc:
                raise ImageValidationError(
                    "Không thể giải mã nội dung ảnh (tệp có thể bị lỗi).",
                    status_code=400,
                ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels

    return ValidatedImage(
        rgb_image=rgb_image,
        original_width=width,
        original_height=height,
        image_format=img_format,
        byte_size=byte_size,
    )


def apply_heatmap_colormap(heatmap_2d: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap into an RGB uint8 image without matplotlib/cv2."""
    heat = np.clip(heatmap_2d.astype(np.float32), 0.0, 1.0)
    flat = heat.ravel()
    r = np.interp(flat, _COLORMAP_STOPS, _COLORMAP_RGB[:, 0])
    g = np.interp(flat, _COLORMAP_STOPS, _COLORMAP_RGB[:, 1])
    b = np.interp(flat, _COLORMAP_STOPS, _COLORMAP_RGB[:, 2])
    rgb = np.stack([r, g, b], axis=-1).reshape((*heat.shape, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def blend_gradcam_overlay(base_rgb: Image.Image, heatmap_2d: np.ndarray) -> Image.Image:
    """Blend a [0, 1] 2D Grad-CAM map onto the resized RGB leaf image."""
    base_arr = np.asarray(base_rgb, dtype=np.float32)
    heat_rgb = apply_heatmap_colormap(heatmap_2d).astype(np.float32)
    # Keep background clear while emphasizing high-activation regions.
    alpha = (0.14 + 0.48 * np.clip(heatmap_2d, 0.0, 1.0))[..., None].astype(np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * heat_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def image_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL Image as lossless PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def png_bytes_to_data_url(png_bytes: bytes) -> str:
    """Convert raw PNG bytes into a browser-ready base64 data URI."""
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class RiceLeafPredictor:
    """Thread-safe MobileNetV2 predictor with real Grad-CAM generation."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            self.model_path, map_location=self.device, weights_only=True
        )

        self.class_names: list[str] = list(checkpoint["class_names"])
        self.class_names_vi: dict[str, str] = dict(checkpoint.get("class_names_vi", {}))
        input_size = checkpoint.get("input_size", [224, 224])
        self.input_height = int(input_size[0])
        self.input_width = int(input_size[1])

        norm = checkpoint.get("normalization", {})
        mean = norm.get("mean", [0.485, 0.456, 0.406])
        std = norm.get("std", [0.229, 0.224, 0.225])
        self._mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        dropout = float(checkpoint.get("dropout", 0.3))
        model = mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.last_channel, len(self.class_names)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self.model = model.to(self.device)
        self._gradcam_lock = threading.Lock()

    def _preprocess(self, rgb_image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
        resized = rgb_image.resize(
            (self.input_width, self.input_height), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        normalized = (tensor - self._mean) / self._std
        return resized, normalized

    def _compute_gradcam(
        self, input_tensor: torch.Tensor, target_index: int | None = None
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Run forward + Grad-CAM backward pass against `model.features[-1]`."""
        activations: torch.Tensor | None = None

        def _capture_activation(
            _module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor
        ) -> None:
            nonlocal activations
            activations = output

        target_layer = self.model.features[-1]
        with self._gradcam_lock:
            handle = target_layer.register_forward_hook(_capture_activation)
            try:
                with torch.enable_grad():
                    x = input_tensor.detach().requires_grad_(True)
                    logits = self.model(x)
                    if activations is None:
                        raise RuntimeError("Grad-CAM hook failed to capture activations.")
                    pred_idx = (
                        int(logits.argmax(dim=1).item())
                        if target_index is None
                        else int(target_index)
                    )
                    score = logits[0, pred_idx]
                    grads = torch.autograd.grad(score, activations, retain_graph=False)[0]
            finally:
                handle.remove()

            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activations.detach()).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam_up = F.interpolate(
                cam,
                size=(self.input_height, self.input_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            cam_np = cam_up.detach().cpu().numpy().astype(np.float32)

        max_val = float(cam_np.max()) if cam_np.size else 0.0
        if max_val > 1e-8:
            cam_np = np.clip(cam_np / max_val, 0.0, 1.0)
        else:
            cam_np = np.zeros((self.input_height, self.input_width), dtype=np.float32)

        return logits.detach(), cam_np

    def predict_bytes(
        self, raw_bytes: bytes, target_class_index: int | None = None
    ) -> dict[str, Any]:
        """Validate image bytes, run inference, compute Grad-CAM, and return rich JSON."""
        validated = validate_and_load_image(raw_bytes)
        t0 = time.perf_counter()

        resized_rgb, input_tensor = self._preprocess(validated.rgb_image)
        logits, heatmap_2d = self._compute_gradcam(
            input_tensor, target_index=target_class_index
        )
        probs_tensor = torch.softmax(logits[0], dim=0).cpu()
        probs = [float(p) for p in probs_tensor.tolist()]
        # Renormalize defensively so sum is strictly 1.0 within IEEE-754 precision.
        prob_sum = sum(probs)
        if prob_sum > 0:
            probs = [p / prob_sum for p in probs]

        pred_idx = int(np.argmax(probs))
        pred_en = self.class_names[pred_idx]
        meta = DISEASE_METADATA.get(pred_en, {})
        pred_vi = meta.get("label_vi", self.class_names_vi.get(pred_en, pred_en))

        overlay_rgb = blend_gradcam_overlay(resized_rgb, heatmap_2d)
        original_png = image_to_png_bytes(resized_rgb)
        gradcam_png = image_to_png_bytes(overlay_rgb)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probabilities = []
        for idx, cls_en in enumerate(self.class_names):
            cls_meta = DISEASE_METADATA.get(cls_en, {})
            probabilities.append(
                {
                    "class_name": cls_en,
                    "class_name_vi": cls_meta.get(
                        "label_vi", self.class_names_vi.get(cls_en, cls_en)
                    ),
                    "probability": probs[idx],
                    "percentage": round(probs[idx] * 100.0, 2),
                }
            )
        probabilities_sorted = sorted(
            probabilities, key=lambda item: item["probability"], reverse=True
        )

        return {
            "prediction": {
                "class_index": pred_idx,
                "class_name": pred_en,
                "class_name_vi": pred_vi,
                "confidence": probs[pred_idx],
                "confidence_percent": round(probs[pred_idx] * 100.0, 2),
                "pathogen": meta.get("pathogen", ""),
                "symptoms": meta.get("symptoms", ""),
                "recommendation": meta.get("recommendation", ""),
            },
            "probabilities": probabilities,
            "probabilities_sorted": probabilities_sorted,
            "inference_ms": elapsed_ms,
            "device": str(self.device),
            "image_meta": {
                "format": validated.image_format,
                "original_width": validated.original_width,
                "original_height": validated.original_height,
                "input_width": self.input_width,
                "input_height": self.input_height,
                "byte_size": validated.byte_size,
            },
            "visuals": {
                "original_png_base64": png_bytes_to_data_url(original_png),
                "gradcam_png_base64": png_bytes_to_data_url(gradcam_png),
            },
        }


_PREDICTOR_LOCK = threading.Lock()
_PREDICTOR_CACHE: dict[Path, RiceLeafPredictor] = {}


def get_predictor(model_path: Path | str = DEFAULT_MODEL_PATH) -> RiceLeafPredictor:
    """Return a cached singleton RiceLeafPredictor for the given checkpoint path."""
    resolved = Path(model_path).resolve()
    with _PREDICTOR_LOCK:
        predictor = _PREDICTOR_CACHE.get(resolved)
        if predictor is None:
            predictor = RiceLeafPredictor(resolved)
            _PREDICTOR_CACHE[resolved] = predictor
        return predictor
