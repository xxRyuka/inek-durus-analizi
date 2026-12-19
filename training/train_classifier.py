"""Genişletilmiş v2.3 veri setiyle 3-sınıflı (lying, standing, not_cow) + çift çıktılı (logits + embedding) ConvNeXt-Tiny eğitir."""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from training.add_embedding_output import expose_embedding_output

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PAD_BGR = tuple(int(round(v * 255)) for v in reversed(IMAGENET_MEAN))
CLASS_ORDER_V23 = ["lying", "standing", "not_cow"]


def _letterbox_bgr(image: np.ndarray, side: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = side / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    left = (side - new_w) // 2
    right = side - new_w - left
    top = (side - new_h) // 2
    bottom = side - new_h - top
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_BGR)


def _crop_with_margin(image: np.ndarray, box_norm: list[float], margin_x: float, margin_y: float) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box_norm
    bw, bh = x2 - x1, y2 - y1
    px1 = max(0, int(round((x1 - bw * margin_x) * w)))
    py1 = max(0, int(round((y1 - bh * margin_y) * h)))
    px2 = min(w, int(round((x2 + bw * margin_x) * w)))
    py2 = min(h, int(round((y2 + bh * margin_y) * h)))
    if px2 - px1 < 4 or py2 - py1 < 4:
        return image
    return image[py1:py2, px1:px2]


class PostureCropDataset(Dataset):
    def __init__(self, records: list[dict], image_size: int = 224, train: bool = False) -> None:
        self.records = records
        self.image_size = image_size
        self.train = train
        self._img_cache: dict[str, np.ndarray] = {}
        fill_rgb = tuple(int(round(v * 255)) for v in IMAGENET_MEAN)

        if train:
            self.aug = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomApply(
                        [transforms.ColorJitter(brightness=0.30, contrast=0.28, saturation=0.25, hue=0.04)],
                        p=0.8,
                    ),
                    transforms.RandomApply(
                        [transforms.RandomAffine(degrees=14, translate=(0.06, 0.06), scale=(0.88, 1.08), fill=fill_rgb)],
                        p=0.55,
                    ),
                    transforms.RandomPerspective(distortion_scale=0.14, p=0.25, fill=fill_rgb),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                    transforms.RandomErasing(p=0.25, scale=(0.02, 0.14), ratio=(0.3, 3.3), value=0.0),
                ]
            )
        else:
            self.aug = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )

    def _read(self, path: str) -> np.ndarray:
        if path not in self._img_cache:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Görüntü okunamadı: {path}")
            if len(self._img_cache) < 2500:
                self._img_cache[path] = img
            return img
        return self._img_cache[path]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        img = self._read(rec["image_path"])
        box = rec["box_norm"]
        if self.train:
            mx = random.uniform(-0.02, 0.22)
            my = random.uniform(-0.02, 0.22)
            jx = random.uniform(-0.04, 0.04) * (box[2] - box[0])
            jy = random.uniform(-0.04, 0.04) * (box[3] - box[1])
            jittered = [box[0] + jx, box[1] + jy, box[2] + jx, box[3] + jy]
            crop = _crop_with_margin(img, jittered, mx, my)
        else:
            margin = 0.08 if rec["domain"] not in ("video", "not_cow") else 0.02
            crop = _crop_with_margin(img, box, margin, margin)

        square = _letterbox_bgr(crop, self.image_size)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        tensor = self.aug(rgb)
        return tensor, int(rec["class_id"]), rec["domain"]


def _build_balanced_sampler(records: list[dict], num_samples: int = 6800) -> WeightedRandomSampler:
    """Alan (barn/photo/video/not_cow) x Sınıf bazında dengeli 3-sınıflı örnekleme."""
    has_not_cow = any(r["class_id"] == 2 for r in records)
    if has_not_cow:
        bucket_target = {
            ("barn", 0): 0.16,
            ("barn", 1): 0.16,
            ("photo", 0): 0.11,
            ("photo", 1): 0.11,
            ("video", 0): 0.12,
            ("video", 1): 0.12,
            ("not_cow", 2): 0.22,
        }
    else:
        bucket_target = {
            ("barn", 0): 0.20,
            ("barn", 1): 0.20,
            ("photo", 0): 0.14,
            ("photo", 1): 0.14,
            ("video", 0): 0.16,
            ("video", 1): 0.16,
        }
    bucket_counts = Counter((r["domain"], r["class_id"]) for r in records)
    weights = []
    for r in records:
        key = (r["domain"], r["class_id"])
        target_w = bucket_target.get(key, 0.05)
        weights.append(target_w / max(1, bucket_counts[key]))
    return WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_domains: list[str] = []

    for x, y, doms in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
        all_domains.extend(doms)

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = np.argmax(logits_np, axis=1)

    metrics: dict[str, float] = {}
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(all_domains):
        by_dom[d].append(i)

    posture_f1s = []
    for d in ("barn", "photo", "video"):
        if d not in by_dom:
            continue
        idxs = by_dom[d]
        sub_y = labels_np[idxs]
        # Duruş doğrulaması için 3 sınıflı tam tahminde sığır -> not_cow hatasını da cezalandır!
        sub_p = preds_np[idxs]
        f1 = float(f1_score(sub_y, sub_p, labels=[0, 1], average="macro", zero_division=0))
        acc = float((sub_y == sub_p).mean())
        metrics[f"{d}_f1"] = f1
        metrics[f"{d}_acc"] = acc
        posture_f1s.append(f1)

    posture_avg = float(np.mean(posture_f1s)) if posture_f1s else 0.0
    if "not_cow" in by_dom:
        is_nc_true = (labels_np == 2).astype(int)
        is_nc_pred = (preds_np == 2).astype(int)
        nc_f1 = float(f1_score(is_nc_true, is_nc_pred, average="binary", zero_division=0))
        nc_recall = float((preds_np[by_dom["not_cow"]] == 2).mean())
        metrics["not_cow_f1"] = nc_f1
        metrics["not_cow_recall"] = nc_recall
        metrics["balanced_domain_f1"] = 0.75 * posture_avg + 0.25 * nc_f1
    else:
        metrics["balanced_domain_f1"] = posture_avg
    return metrics, logits_np, labels_np


def _calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    log_temp = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.3, 5.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(0.5, 3.5).item())


def train_and_export(
    root: Path,
    backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
    image_size: int = 224,
    epochs: int = 14,
) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    prepared = json.loads((root / "data" / "prepared_v2" / "prepared_manifest.json").read_text(encoding="utf-8"))
    all_samples = prepared["crop_samples"]
    train_records = [r for r in all_samples if r["split"] == "train"]
    val_records = [r for r in all_samples if r["split"] == "val"]

    print(
        f"Sınıflandırıcı v2.3 (3-sınıf: lying/standing/not_cow) eğitimi: {backbone_name} ({image_size}x{image_size}) | "
        f"train={len(train_records)}, val={len(val_records)}",
        flush=True,
    )

    train_ds = PostureCropDataset(train_records, image_size=image_size, train=True)
    val_ds = PostureCropDataset(val_records, image_size=image_size, train=False)

    sampler = _build_balanced_sampler(train_records, num_samples=6800)
    train_loader = DataLoader(train_ds, batch_size=48, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim cihazı: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    local_weights = root / "data" / "prepared_v2" / "pretrained" / f"{backbone_name}.pt"
    if local_weights.is_file():
        model = timm.create_model(backbone_name, pretrained=False, num_classes=3, drop_rate=0.25, drop_path_rate=0.15)
        state = torch.load(local_weights, map_location="cpu", weights_only=True)
        filtered = {k: v for k, v in state.items() if not k.startswith(("classifier.", "fc.", "head.fc."))}
        missing, _unexpected = model.load_state_dict(filtered, strict=False)
        print(f"Yerel ImageNet-22k ağırlıkları yüklendi ({len(filtered)} tensör, başlık 3-sınıf sıfırdan: {missing})", flush=True)
    else:
        model = timm.create_model(backbone_name, pretrained=True, num_classes=3, drop_rate=0.25, drop_path_rate=0.15)
    model.to(device)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 8.0e-5, "weight_decay": 2e-2},
            {"params": head_params, "lr": 8.0e-4, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, float] = {}
    best_val_logits = None
    best_val_labels = None

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for x, y, _doms in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        metrics, val_logits, val_labels = _evaluate(model, val_loader, device)
        score = metrics["balanced_domain_f1"]
        print(
            f"[Accurate] Epoch {epoch:02d}/{epochs} | loss={running_loss / max(1, steps):.4f} | "
            f"barn={metrics.get('barn_f1', 0):.3f} | photo={metrics.get('photo_f1', 0):.3f} | "
            f"video={metrics.get('video_f1', 0):.3f} | not_cow={metrics.get('not_cow_f1', 0):.3f} "
            f"(rec={metrics.get('not_cow_recall', 0):.3f}) | score={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = metrics
            best_val_logits = val_logits
            best_val_labels = val_labels
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_val_logits is not None and best_val_labels is not None
    model.load_state_dict(best_state)
    model.eval().to("cpu")

    temperature = _calibrate_temperature(best_val_logits, best_val_labels)
    print(f"[Accurate] Kalibrasyon T={temperature:.3f} | Süre={time.perf_counter() - t_start:.1f}s", flush=True)

    target_onnx = root / "models" / "posture_classifier.onnx"
    target_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(target_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(target_onnx), **export_kwargs)

    expose_embedding_output(target_onnx)

    det_summary_path = root / "data" / "prepared_v2" / "detector_summary.json"
    det_summary = (
        json.loads(det_summary_path.read_text(encoding="utf-8"))
        if det_summary_path.is_file()
        else {"architecture": "yolo11", "onnx_path": "cow_detector.onnx", "input_size": 640}
    )

    acc_spec = {
        "path": target_onnx.name,
        "input_size": image_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "temperature": round(temperature, 4),
        "crop_margin": 0.08,
        "default_review_threshold": 0.65,
        "not_cow_threshold": 0.50,
        "architecture": "convnext_tiny",
        "class_order": CLASS_ORDER_V23,
    }

    manifest_path = root / "models" / "manifest.json"
    existing_profiles = {}
    if manifest_path.is_file():
        old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_profiles = old_m.get("classifier_profiles", {})

    existing_profiles["accurate"] = acc_spec
    manifest = {
        "version": "2.3.0",
        "description": "CattleVision v2.3 — 3-Sınıflı Dedektör (cow/person/other) + 3-Sınıflı Veto Sınıflandırıcılar + IoS Çift-Kutu Bastırma + ByteTrack Re-ID",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detector": {
            "path": det_summary.get("onnx_path", "cow_detector.onnx"),
            "input_size": int(det_summary.get("input_size", 640)),
            "cow_class_ids": [0],
            "default_confidence": 0.34,
            "nms_iou": 0.50,
            "nested_ios_threshold": 0.80,
            "confuser_margin": 0.08,
            "architecture": "yolo11",
        },
        "classifier": acc_spec,
        "classifier_profiles": existing_profiles,
        "metrics": {
            "detector_val": det_summary,
            "classifier_val": {k: round(v, 4) for k, v in best_metrics.items()},
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Model manifesti (v2.3.0) yazıldı: {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    train_and_export(Path(__file__).resolve().parents[1])
