"""FastAPI web server for RiceLeaf AI diagnosis, Grad-CAM, and scientific audit."""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from rice_inference import (
    DEFAULT_MODEL_PATH,
    DISEASE_METADATA,
    MAX_FILE_BYTES,
    ImageValidationError,
    RiceLeafPredictor,
    get_predictor,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
ASSETS_DIR = PROJECT_ROOT / "assets"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
DATA_DIR = (PROJECT_ROOT / "data").resolve()

NOTEBOOK_BASELINE = {
    "source": "rice_leaf_disease_detection.ipynb (Colab TF/Keras)",
    "split": "80% Train (96) / 20% Val (24) — không tách Test độc lập",
    "val_accuracy": 0.9167,
    "val_samples": 24,
    "note": (
        "Đo trên val_gen (n=24) dùng chung cho EarlyStopping và ReduceLROnPlateau; "
        "chưa có deduplication hash và chưa khóa toàn bộ seed."
    ),
}

app = FastAPI(
    title="RiceLeaf AI",
    description="Chẩn đoán 3 bệnh lá lúa bằng PyTorch MobileNetV2 và Grad-CAM.",
    version="1.0.0",
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


def _load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.is_file():
        return {}
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _get_predictor_safe() -> RiceLeafPredictor:
    return get_predictor(DEFAULT_MODEL_PATH)


def _resolve_allowed_samples(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    samples_raw = metrics.get("test_samples", [])
    resolved_samples: list[dict[str, Any]] = []

    for item in samples_raw:
        rel_path = str(item.get("relative_path", ""))
        sample_id = str(item.get("id", ""))
        if not rel_path or not sample_id:
            continue
        candidate = (PROJECT_ROOT / rel_path).resolve()
        available = candidate.is_relative_to(DATA_DIR) and candidate.is_file()
        resolved_samples.append(
            {
                "id": sample_id,
                "filename": item.get("filename", candidate.name),
                "class_name": item.get("class_name", ""),
                "class_name_vi": item.get("class_name_vi", ""),
                "relative_path": rel_path,
                "available": available,
                "url": f"/api/sample-image?id={sample_id}",
            }
        )
    return resolved_samples


def _validate_sample_lookup(
    metrics: dict[str, Any], sample_id: str | None, sample_path: str | None
) -> Path:
    if not sample_id and not sample_path:
        raise ImageValidationError("Cần cung cấp tham số 'id' hoặc 'path'.", status_code=400)

    for raw in (sample_id, sample_path):
        if raw is None:
            continue
        normalized = raw.replace("\\", "/")
        if (
            "\x00" in raw
            or raw.startswith(("/", "\\"))
            or ":" in raw
            or ".." in normalized.split("/")
        ):
            raise ImageValidationError(
                "Đường dẫn ảnh mẫu không hợp lệ (bị từ chối vì lý do bảo mật).",
                status_code=400,
            )

    samples = metrics.get("test_samples", [])
    matched: dict[str, Any] | None = None
    if sample_id:
        for item in samples:
            if item.get("id") == sample_id:
                matched = item
                break
    elif sample_path:
        norm_req = sample_path.replace("\\", "/").lstrip("./")
        for item in samples:
            if item.get("relative_path") == norm_req:
                matched = item
                break

    if matched is None:
        raise ImageValidationError(
            "Ảnh mẫu không nằm trong danh sách tập Test hợp lệ.",
            status_code=403,
        )

    rel_path = str(matched["relative_path"])
    candidate = (PROJECT_ROOT / rel_path).resolve()
    if not candidate.is_relative_to(DATA_DIR):
        raise ImageValidationError(
            "Đường dẫn ảnh mẫu nằm ngoài thư mục data/ hợp lệ.",
            status_code=403,
        )
    if not candidate.is_file():
        raise ImageValidationError(
            "Ảnh mẫu chưa tồn tại trên đĩa (thư mục data/ chưa được tải về).",
            status_code=404,
        )
    return candidate


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(512 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise ImageValidationError(
                f"Dung lượng tệp vượt quá giới hạn tối đa {max_bytes // (1024 * 1024)} MB.",
                status_code=413,
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_body_limited(request: Request, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise ImageValidationError(
                f"Dung lượng yêu cầu vượt quá giới hạn tối đa {max_bytes // (1024 * 1024)} MB.",
                status_code=413,
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    predictor = _get_predictor_safe()
    return {
        "status": "ok",
        "model_loaded": True,
        "device": str(predictor.device),
        "model_path": predictor.model_path.relative_to(PROJECT_ROOT).as_posix(),
    }


@app.get("/api/info")
async def info() -> dict[str, Any]:
    predictor = _get_predictor_safe()
    metrics = _load_metrics()
    samples = _resolve_allowed_samples(metrics)
    data_available = any(item["available"] for item in samples)

    return {
        "app_name": "RiceLeaf AI",
        "version": "1.0.0",
        "device": str(predictor.device),
        "class_names": predictor.class_names,
        "disease_metadata": DISEASE_METADATA,
        "limits": {
            "max_file_bytes": MAX_FILE_BYTES,
            "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
            "allowed_formats": ["JPEG", "PNG", "WEBP"],
            "max_dimension_px": 8192,
            "max_pixels": 25_000_000,
        },
        "data_available": data_available,
        "available_test_samples": sum(1 for item in samples if item["available"]),
        "metrics": metrics,
        "notebook_baseline": NOTEBOOK_BASELINE,
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    metrics = _load_metrics()
    samples = _resolve_allowed_samples(metrics)
    available_samples = [s for s in samples if s["available"]]
    return {
        "data_available": len(available_samples) > 0,
        "available_count": len(available_samples),
        "total_test_count": len(samples),
        "samples": available_samples,
    }


@app.get("/api/sample-image")
async def get_sample_image(
    id: str | None = Query(default=None),
    path: str | None = Query(default=None),
) -> Any:
    metrics = _load_metrics()
    try:
        resolved = _validate_sample_lookup(metrics, sample_id=id, sample_path=path)
    except ImageValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )
    return FileResponse(resolved)


@app.post("/api/predict")
async def predict(request: Request) -> JSONResponse:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_FILE_BYTES + (2 * 1024 * 1024):
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Kích thước dữ liệu tải lên vượt quá giới hạn 15 MB."},
                )
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "Header Content-Length không hợp lệ."},
            )

    content_type = (request.headers.get("content-type") or "").lower()
    raw_bytes: bytes

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Thiếu tệp ảnh ở trường 'file' (multipart/form-data)."},
                )
            try:
                raw_bytes = await _read_upload_limited(upload, MAX_FILE_BYTES)
            except ImageValidationError as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"detail": exc.message},
                )
        finally:
            await form.close()
    elif content_type.startswith("application/json"):
        try:
            body_bytes = await _read_body_limited(request, 1024 * 1024)
            json.loads(body_bytes.decode("utf-8"))
        except ImageValidationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.message},
            )
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse(
                status_code=400,
                content={"detail": "Dữ liệu JSON không hợp lệ."},
            )
        return JSONResponse(
            status_code=400,
            content={
                "detail": "Endpoint /api/predict nhận ảnh qua multipart/form-data (trường 'file'), không nhận JSON."
            },
        )
    elif content_type.startswith("image/"):
        try:
            raw_bytes = await _read_body_limited(request, MAX_FILE_BYTES)
        except ImageValidationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.message},
            )
    else:
        return JSONResponse(
            status_code=415 if content_type else 400,
            content={
                "detail": "Định dạng yêu cầu không được hỗ trợ; vui lòng gửi multipart/form-data với trường 'file'."
            },
        )

    predictor = _get_predictor_safe()
    try:
        result = predictor.predict_bytes(raw_bytes)
    except ImageValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    return JSONResponse(status_code=200, content=result)


def _open_browser_later(url: str, delay_sec: float = 1.0) -> None:
    def _worker() -> None:
        threading.Event().wait(delay_sec)
        webbrowser.open(url)

    threading.Thread(target=_worker, daemon=True).start()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RiceLeaf AI FastAPI diagnostic server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8771, help="Bind port (default: 8771)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser on startup.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if not cli_args.no_browser:
        browser_host = "127.0.0.1" if cli_args.host in {"0.0.0.0", "::"} else cli_args.host
        _open_browser_later(f"http://{browser_host}:{cli_args.port}")
    uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="info")
