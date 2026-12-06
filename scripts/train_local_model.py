"""Reproducible PyTorch MobileNetV2 training pipeline for UCI Rice Leaf Diseases (ID 486)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import os
import random
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/486/rice+leaf+diseases.zip"
)
DATASET_LICENSE = "CC BY 4.0"
DATASET_DOI = "https://doi.org/10.24432/C5R013"
CLASS_NAMES = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]
CLASS_NAMES_VI = {
    "Bacterial leaf blight": "Bệnh Bạc Lá",
    "Brown spot": "Bệnh Đốm Nâu",
    "Leaf smut": "Bệnh Đốm Than",
}
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_SEED = 42
MAX_MODEL_SIZE_BYTES = 25 * 1024 * 1024


def set_seed(seed: int) -> None:
    """Lock all relevant random number generators for reproducible training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _is_symlink(member: zipfile.ZipInfo) -> bool:
    return ((member.external_attr >> 16) & 0o170000) == 0o120000


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP archive while strictly blocking Zip Slip and symlink escapes."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_name = member.filename
            if not member_name or member_name.endswith("/"):
                continue
            if _is_symlink(member):
                raise ValueError(f"Blocked symlink entry in archive: {member_name}")
            if os.path.isabs(member_name) or ":" in member_name:
                raise ValueError(f"Blocked absolute path in archive: {member_name}")

            rel_parts = Path(member_name).parts
            if any(part == ".." for part in rel_parts):
                raise ValueError(f"Blocked parent traversal in archive: {member_name}")

            target_path = (dest_root / member_name).resolve()
            if not target_path.is_relative_to(dest_root):
                raise ValueError(f"Blocked Zip Slip path: {member_name}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _has_complete_dataset(data_dir: Path, class_names: list[str]) -> bool:
    for cls in class_names:
        cls_dir = data_dir / cls
        if not cls_dir.is_dir():
            return False
        images = [
            p
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        ]
        if not images:
            return False
    return True


def _normalize_extracted_layout(extract_root: Path, data_dir: Path) -> None:
    """Place the 3 class folders directly under `data_dir` after extraction."""
    # Some archives wrap class folders in an outer directory or nested zip files.
    for nested_zip in list(extract_root.rglob("*.zip")):
        nested_dest = nested_zip.parent / nested_zip.stem
        safe_extract_zip(nested_zip, nested_dest)
        nested_zip.unlink()

    data_dir.mkdir(parents=True, exist_ok=True)
    for cls in CLASS_NAMES:
        matches = [
            p for p in extract_root.rglob(cls) if p.is_dir()
        ]
        if not matches:
            raise FileNotFoundError(
                f"Expected class folder '{cls}' not found in downloaded archive."
            )
        src_cls = matches[0]
        dst_cls = data_dir / cls
        if dst_cls.exists():
            shutil.rmtree(dst_cls)
        shutil.copytree(src_cls, dst_cls)


def ensure_dataset(data_dir: Path, skip_download: bool = False) -> bool:
    """Ensure the 3-class UCI dataset exists under `data_dir`; returns True if downloaded."""
    if _has_complete_dataset(data_dir, CLASS_NAMES):
        print(f"[DATA] Found complete 3-class dataset at '{data_dir}', skipping download.")
        return False

    if skip_download:
        raise FileNotFoundError(
            f"Dataset missing at '{data_dir}' and --skip-download was set."
        )

    print(f"[DATA] Downloading UCI ID 486 from {UCI_DATASET_URL} ...")
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        zip_path = tmpdir / "rice_leaf_diseases.zip"
        req = urllib.request.Request(
            UCI_DATASET_URL,
            headers={
                "User-Agent": "RiceLeafAI-Trainer/1.0",
                "Connection": "close",
            },
        )
        last_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                downloaded = 0
                next_log_mb = 2
                with (
                    urllib.request.urlopen(req, timeout=60) as resp,
                    open(zip_path, "wb") as f,
                ):
                    while chunk := resp.read(256 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_log_mb * 1024 * 1024:
                            print(
                                f"[DATA] Downloaded {downloaded / (1024 * 1024):.1f} MB..."
                            )
                            next_log_mb += 2
                extract_root = tmpdir / f"extracted_{attempt}"
                safe_extract_zip(zip_path, extract_root)
                _normalize_extracted_layout(extract_root, data_dir)
                last_err = None
                break
            except (
                http.client.HTTPException,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                zipfile.BadZipFile,
            ) as exc:
                last_err = exc
                if attempt < 5:
                    wait_sec = 3 * attempt
                    print(
                        f"[DATA] Download/extract attempt {attempt} failed ({exc}); "
                        f"retrying in {wait_sec}s..."
                    )
                    time.sleep(wait_sec)
        if last_err is not None:
            raise last_err

    if not _has_complete_dataset(data_dir, CLASS_NAMES):
        raise RuntimeError(f"Dataset extraction incomplete under '{data_dir}'.")
    print(f"[DATA] Dataset ready at '{data_dir}'.")
    return True


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_and_deduplicate(
    data_dir: Path, class_names: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect image paths deterministically and deduplicate by SHA-256."""
    seen_hashes: dict[str, str] = {}
    unique_records: list[dict[str, Any]] = []
    duplicate_records: list[dict[str, str]] = []
    raw_per_class: dict[str, int] = {}
    unique_per_class: dict[str, int] = {}

    for label_idx, cls in enumerate(class_names):
        cls_dir = data_dir / cls
        files = sorted(
            [
                p
                for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
            ],
            key=lambda p: p.name.lower(),
        )
        raw_per_class[cls] = len(files)
        unique_per_class[cls] = 0

        for img_path in files:
            digest = _file_sha256(img_path)
            if digest in seen_hashes:
                duplicate_records.append(
                    {
                        "duplicate_path": img_path.as_posix(),
                        "original_path": seen_hashes[digest],
                        "class_name": cls,
                        "sha256": digest,
                    }
                )
                continue
            seen_hashes[digest] = img_path.as_posix()
            unique_per_class[cls] += 1
            unique_records.append(
                {
                    "path": img_path,
                    "label": label_idx,
                    "class_name": cls,
                    "sha256": digest,
                }
            )

    summary = {
        "total_raw_images": sum(raw_per_class.values()),
        "duplicates_removed": len(duplicate_records),
        "total_unique_images": len(unique_records),
        "raw_per_class": raw_per_class,
        "unique_per_class": unique_per_class,
        "duplicate_details": duplicate_records,
    }
    return unique_records, summary


def stratified_split(
    records: list[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into 70% Train / 15% Val / 15% Test without leakage."""
    labels = [r["label"] for r in records]
    train_recs, temp_recs = train_test_split(
        records,
        test_size=0.30,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [r["label"] for r in temp_recs]
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed,
    )

    train_hashes = {r["sha256"] for r in train_recs}
    val_hashes = {r["sha256"] for r in val_recs}
    test_hashes = {r["sha256"] for r in test_recs}
    assert not (train_hashes & val_hashes), "Hash leakage between train and val!"
    assert not (train_hashes & test_hashes), "Hash leakage between train and test!"
    assert not (val_hashes & test_hashes), "Hash leakage between val and test!"

    return train_recs, val_recs, test_recs


class RiceLeafDataset(Dataset):
    """Dataset loading RGB rice leaf images with EXIF orientation normalization."""

    def __init__(self, records: list[dict[str, Any]], transform: transforms.Compose):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec["path"]) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        tensor = self.transform(rgb)
        return tensor, rec["label"]


def build_transforms(image_size: int = IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    """Create separate Train (augmented) and Eval (clean resize + normalize) transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def set_batchnorm_eval(model: nn.Module) -> None:
    """Keep all BatchNorm2d layers in eval mode to stabilize small-batch fine-tuning."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def build_mobilenetv2(num_classes: int = 3, dropout: float = 0.3) -> nn.Module:
    """Build ImageNet-pretrained MobileNetV2 with a 3-class classifier head."""
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes),
    )
    return model


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * inputs.size(0)
            total_samples += inputs.size(0)
            preds = logits.argmax(dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    return avg_loss, float(acc), y_true, y_pred


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_backbone: bool,
) -> tuple[float, float]:
    model.train()
    if freeze_backbone:
        model.features.eval()
    set_batchnorm_eval(model)

    total_loss = 0.0
    correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * inputs.size(0)
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += inputs.size(0)

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1)


def _split_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {cls: 0 for cls in CLASS_NAMES}
    for rec in records:
        counts[rec["class_name"]] += 1
    return counts


def train_and_evaluate(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    project_root = Path(__file__).resolve().parent.parent
    data_dir = (project_root / args.data_dir).resolve()
    model_out = (project_root / args.model_out).resolve()
    metrics_out = (project_root / args.metrics_out).resolve()

    ensure_dataset(data_dir, skip_download=args.skip_download)
    records, dedup_summary = collect_and_deduplicate(data_dir, CLASS_NAMES)
    print(
        f"[DEDUP] Raw={dedup_summary['total_raw_images']} | "
        f"Duplicates removed={dedup_summary['duplicates_removed']} | "
        f"Unique={dedup_summary['total_unique_images']}"
    )

    train_recs, val_recs, test_recs = stratified_split(records, seed=args.seed)
    print(
        f"[SPLIT] Train={len(train_recs)} | Val={len(val_recs)} | Test={len(test_recs)}"
    )

    train_tf, eval_tf = build_transforms(IMAGE_SIZE)
    train_ds = RiceLeafDataset(train_recs, train_tf)
    val_ds = RiceLeafDataset(val_recs, eval_tf)
    test_ds = RiceLeafDataset(test_recs, eval_tf)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    )
    print(f"[TRAIN] Device: {device} ({device_name})")

    model = build_mobilenetv2(num_classes=len(CLASS_NAMES), dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()

    # Stage 1: Freeze all feature blocks and train only classifier head.
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    opt_stage1 = torch.optim.AdamW(
        model.classifier.parameters(), lr=args.lr_stage1, weight_decay=1e-4
    )
    sched_stage1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_stage1, T_max=max(args.epochs_stage1, 1)
    )

    best_score = (-1.0, float("-inf"))  # (val_acc, -val_loss)
    best_state = copy.deepcopy(model.state_dict())
    best_meta: dict[str, Any] = {"stage": 1, "epoch": 0, "val_acc": 0.0, "val_loss": 0.0}
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs_stage1 + 1):
        tr_loss, tr_acc = _train_one_epoch(
            model, train_loader, criterion, opt_stage1, device, freeze_backbone=True
        )
        sched_stage1.step()
        val_loss, val_acc, _, _ = _evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "stage": 1,
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        score = (round(val_acc, 6), -val_loss)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_meta = {
                "stage": 1,
                "epoch": epoch,
                "val_acc": round(val_acc, 4),
                "val_loss": round(val_loss, 4),
            }
        print(
            f"[Stage 1 | Ep {epoch:02d}/{args.epochs_stage1:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    # Restore best Stage 1 checkpoint before Stage 2 fine-tuning.
    model.load_state_dict(best_state)

    # Stage 2: Unfreeze last 3 blocks of features while keeping all BatchNorm2d in eval().
    for block in model.features[-3:]:
        for module in block.modules():
            if isinstance(module, nn.BatchNorm2d):
                for param in module.parameters():
                    param.requires_grad = False
            else:
                for param in module.parameters():
                    param.requires_grad = True

    trainable_backbone_params = [
        p for p in model.features[-3:].parameters() if p.requires_grad
    ]
    opt_stage2 = torch.optim.AdamW(
        [
            {"params": trainable_backbone_params, "lr": args.lr_stage2},
            {"params": model.classifier.parameters(), "lr": args.lr_stage2 * 2.0},
        ],
        weight_decay=1e-4,
    )
    sched_stage2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_stage2, T_max=max(args.epochs_stage2, 1)
    )

    for epoch in range(1, args.epochs_stage2 + 1):
        tr_loss, tr_acc = _train_one_epoch(
            model, train_loader, criterion, opt_stage2, device, freeze_backbone=False
        )
        sched_stage2.step()
        val_loss, val_acc, _, _ = _evaluate(model, val_loader, criterion, device)
        global_ep = args.epochs_stage1 + epoch
        history.append(
            {
                "stage": 2,
                "epoch": global_ep,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        score = (round(val_acc, 6), -val_loss)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_meta = {
                "stage": 2,
                "epoch": global_ep,
                "val_acc": round(val_acc, 4),
                "val_loss": round(val_loss, 4),
            }
        print(
            f"[Stage 2 | Ep {epoch:02d}/{args.epochs_stage2:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    # Evaluate once on the held-out Test set using the best Validation checkpoint.
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = _evaluate(
        model, test_loader, criterion, device
    )

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()

    per_class = {}
    for idx, cls in enumerate(CLASS_NAMES):
        per_class[cls] = {
            "label_vi": CLASS_NAMES_VI[cls],
            "precision": round(float(precisions[idx]), 4),
            "recall": round(float(recalls[idx]), 4),
            "f1_score": round(float(f1s[idx]), 4),
            "support": int(supports[idx]),
        }

    print(
        f"\n[TEST] Held-out Test (n={len(test_recs)}): "
        f"accuracy={test_acc:.4f} | macro_f1={macro_f1:.4f} | test_loss={test_loss:.4f}"
    )
    print(f"[TEST] Confusion Matrix: {cm}")

    # Save compact checkpoint (weights on CPU + metadata only).
    model_out.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {k: v.detach().cpu() for k, v in best_state.items()}
    checkpoint = {
        "architecture": "mobilenet_v2",
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "class_names_vi": CLASS_NAMES_VI,
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "dropout": args.dropout,
        "gradcam_target_layer": "features[-1]",
        "seed": args.seed,
        "model_state_dict": cpu_state_dict,
    }
    torch.save(checkpoint, model_out)
    model_size_bytes = model_out.stat().st_size
    if model_size_bytes >= MAX_MODEL_SIZE_BYTES:
        raise RuntimeError(
            f"Checkpoint {model_out} is {model_size_bytes} bytes (>= 25 MB limit)."
        )
    print(
        f"[SAVE] Saved model checkpoint to '{model_out}' "
        f"({model_size_bytes / (1024 * 1024):.2f} MB)"
    )

    test_samples = []
    for idx, rec in enumerate(test_recs):
        rel_path = rec["path"].resolve().relative_to(project_root).as_posix()
        test_samples.append(
            {
                "id": f"test_{idx:02d}_{rec['path'].stem}",
                "filename": rec["path"].name,
                "class_name": rec["class_name"],
                "class_name_vi": CLASS_NAMES_VI[rec["class_name"]],
                "relative_path": rel_path,
            }
        )

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCI ML Repository — Rice Leaf Diseases (ID 486)",
            "source_url": UCI_DATASET_URL,
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "deduplication": dedup_summary,
        },
        "splits": {
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "counts": {
                "train": len(train_recs),
                "val": len(val_recs),
                "test": len(test_recs),
            },
            "per_class": {
                "train": _split_counts(train_recs),
                "val": _split_counts(val_recs),
                "test": _split_counts(test_recs),
            },
        },
        "training": {
            "architecture": "MobileNetV2 (torchvision IMAGENET1K_V1)",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "stage1_epochs": args.epochs_stage1,
            "stage1_lr": args.lr_stage1,
            "stage2_epochs": args.epochs_stage2,
            "stage2_lr_backbone": args.lr_stage2,
            "stage2_lr_head": args.lr_stage2 * 2.0,
            "stage2_unfrozen_blocks": "features[-3:] (BatchNorm2d kept in eval)",
            "best_val_checkpoint": best_meta,
            "history": history,
        },
        "test_metrics": {
            "accuracy": round(float(test_acc), 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "test_loss": round(float(test_loss), 4),
            "per_class": per_class,
            "confusion_matrix": cm,
            "class_order": CLASS_NAMES,
        },
        "hardware": {
            "device": str(device),
            "device_name": device_name,
            "torch_version": torch.__version__,
            "model_file": model_out.relative_to(project_root).as_posix(),
            "model_size_bytes": model_size_bytes,
            "model_size_mb": round(model_size_bytes / (1024 * 1024), 2),
        },
        "test_samples": test_samples,
    }

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"[SAVE] Saved metrics report to '{metrics_out}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PyTorch MobileNetV2 on UCI Rice Leaf Diseases (ID 486)."
    )
    parser.add_argument("--data-dir", default="data/rice_leaf_diseases")
    parser.add_argument("--model-out", default="models/mobilenetv2_rice_leaf.pt")
    parser.add_argument("--metrics-out", default="models/metrics.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs-stage1", type=int, default=25)
    parser.add_argument("--epochs-stage2", type=int, default=20)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-stage2", type=float, default=8e-5)
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
