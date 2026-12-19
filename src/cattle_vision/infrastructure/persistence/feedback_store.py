"""Aktif öğrenme (Human-in-the-Loop) için kullanıcı etiket düzeltme ve geri bildirim deposu."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cattle_vision.domain.models import CowObservation


def default_feedback_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "CattleVision" / "feedback"
    return Path.home() / ".cattle_vision" / "feedback"


class FeedbackStore:
    """Kullanıcının düzelttiği inek kırpımlarını yeniden eğitim için temiz biçimde biriktirir."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir or default_feedback_dir()

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def save_correction(
        self,
        frame_bgr: np.ndarray,
        observation: CowObservation,
        corrected_label: str,  # "lying" | "standing" | "not_cow"
        source_name: str,
    ) -> Path:
        label_key = corrected_label.strip().lower()
        if label_key not in ("lying", "standing", "not_cow"):
            raise ValueError(f"Geçersiz geri bildirim etiketi: {corrected_label}")

        h, w = frame_bgr.shape[:2]
        box = observation.detection.bbox.expand(0.08, w, h)
        x1, y1, x2, y2 = box.to_int_tuple()
        crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            crop = frame_bgr

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_dir = self._base_dir / label_key
        out_dir.mkdir(parents=True, exist_ok=True)
        img_path = out_dir / f"{stamp}.jpg"
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if ok:
            img_path.write_bytes(encoded.tobytes())

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "crop_file": str(img_path.relative_to(self._base_dir)),
            "source_name": source_name,
            "corrected_label": label_key,
            "predicted_label": observation.posture.label.value,
            "predicted_confidence": round(observation.posture.confidence, 4),
            "detection_confidence": round(observation.detection.confidence, 4),
            "bbox": observation.detection.bbox.to_dict(),
        }
        log_path = self._base_dir / "feedback.jsonl"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return img_path

    def count_entries(self) -> int:
        log_path = self._base_dir / "feedback.jsonl"
        if not log_path.is_file():
            return 0
        return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())

    def list_entries(self) -> list[dict]:
        log_path = self._base_dir / "feedback.jsonl"
        if not log_path.is_file():
            return []
        entries: list[dict] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
        return entries

    def undo_last(self) -> bool:
        """Yanlışlıkla kaydedilen son geri bildirim kaydını ve kırpım görselini geri alır."""
        log_path = self._base_dir / "feedback.jsonl"
        if not log_path.is_file():
            return False
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            return False
        last_line = lines.pop()
        try:
            rec = json.loads(last_line)
            crop_rel = rec.get("crop_file")
            if crop_rel:
                (self._base_dir / crop_rel).unlink(missing_ok=True)
        except (ValueError, OSError):
            pass
        log_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        return True
