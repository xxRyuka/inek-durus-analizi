"""Genişletilmiş v2.3 veri setiyle 3-sınıflı (lying, standing, not_cow) Hızlı Profil (EfficientNet-B0, çift çıktılı: logits + embedding) eğitir."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.add_embedding_output import expose_embedding_output
from training.train_classifier import (
    CLASS_ORDER_V23,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PostureCropDataset,
    _build_balanced_sampler,
    _calibrate_temperature,
    _evaluate,
)


def train_fast_profile(root: Path, backbone_name: str = "efficientnet_b0", image_size: int = 224, epochs: int = 16) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    prepared = json.loads((root / "data" / "prepared_v2" / "prepared_manifest.json").read_text(encoding="utf-8"))
    all_samples = prepared["crop_samples"]
    train_records = [r for r in all_samples if r["split"] == "train"]
    val_records = [r for r in all_samples if r["split"] == "val"]

    train_ds = PostureCropDataset(train_records, image_size=image_size, train=True)
    val_ds = PostureCropDataset(val_records, image_size=image_size, train=False)
    train_loader = DataLoader(
        train_ds, batch_size=64, sampler=_build_balanced_sampler(train_records, num_samples=6800), num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_weights = root / "data" / "prepared_v2" / "pretrained" / f"{backbone_name}.pt"
    if local_weights.is_file():
        model = timm.create_model(backbone_name, pretrained=False, num_classes=3, drop_rate=0.25)
        state = torch.load(local_weights, map_location="cpu", weights_only=True)
        filtered = {k: v for k, v in state.items() if not k.startswith(("classifier.", "fc.", "head."))}
        model.load_state_dict(filtered, strict=False)
    else:
        model = timm.create_model(backbone_name, pretrained=True, num_classes=3, drop_rate=0.25)
    model.to(device)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2.0e-4, "weight_decay": 1e-2},
            {"params": head_params, "lr": 1.2e-3, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state = None
    best_metrics = {}
    best_logits = None
    best_labels = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        steps = 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        metrics, logits, labels = _evaluate(model, val_loader, device)
        score = metrics["balanced_domain_f1"]
        print(
            f"[Fast] Epoch {epoch:02d}/{epochs} | loss={loss_sum / max(1, steps):.4f} | "
            f"barn={metrics.get('barn_f1', 0):.3f} | photo={metrics.get('photo_f1', 0):.3f} | "
            f"video={metrics.get('video_f1', 0):.3f} | not_cow={metrics.get('not_cow_f1', 0):.3f} "
            f"(rec={metrics.get('not_cow_recall', 0):.3f}) | score={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = metrics
            best_logits = logits
            best_labels = labels
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_logits is not None and best_labels is not None
    model.load_state_dict(best_state)
    model.eval().to("cpu")
    temperature = _calibrate_temperature(best_logits, best_labels)
    print(f"[Fast] Kalibrasyon T={temperature:.3f} | Süre={time.perf_counter() - t0:.1f}s", flush=True)

    target_onnx = root / "models" / "posture_fast.onnx"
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

    manifest_path = root / "models" / "manifest.json"
    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_data["version"] = "2.3.0"
    fast_spec = {
        "path": target_onnx.name,
        "input_size": image_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "temperature": round(temperature, 4),
        "crop_margin": 0.08,
        "default_review_threshold": 0.65,
        "not_cow_threshold": 0.50,
        "architecture": backbone_name,
        "class_order": CLASS_ORDER_V23,
    }
    m_data.setdefault("classifier_profiles", {})["accurate"] = m_data["classifier"]
    m_data["classifier_profiles"]["fast"] = fast_spec
    m_data.setdefault("metrics", {})["classifier_fast_val"] = {k: round(v, 4) for k, v in best_metrics.items()}
    manifest_path.write_text(json.dumps(m_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest güncellendi (v2.3.0, 3-sınıflı accurate + fast): {manifest_path}", flush=True)
    return m_data


if __name__ == "__main__":
    train_fast_profile(Path(__file__).resolve().parents[1])
