"""Saf domain modelleri — harici ML/UI kütüphanesi bağımlılığı içermez."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})


def is_image_path(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_supported_media_path(path: Path) -> bool:
    return is_image_path(path) or is_video_path(path)


class MediaKind(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    CAMERA = "camera"


class PostureLabel(str, Enum):
    LYING = "lying"
    STANDING = "standing"
    UNCERTAIN = "uncertain"

    @property
    def display_name(self) -> str:
        return {
            PostureLabel.LYING: "Yatıyor",
            PostureLabel.STANDING: "Ayakta",
            PostureLabel.UNCERTAIN: "Belirsiz",
        }[self]

    @property
    def color_hex(self) -> str:
        return {
            PostureLabel.LYING: "#3B82F6",      # Mavi
            PostureLabel.STANDING: "#10B981",   # Zümrüt yeşili
            PostureLabel.UNCERTAIN: "#F59E0B",  # Kehribar
        }[self]

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        return {
            PostureLabel.LYING: (246, 130, 59),
            PostureLabel.STANDING: (129, 185, 16),
            PostureLabel.UNCERTAIN: (11, 158, 245),
        }[self]

    @property
    def color_rgb(self) -> tuple[int, int, int]:
        return {
            PostureLabel.LYING: (59, 130, 246),
            PostureLabel.STANDING: (16, 185, 129),
            PostureLabel.UNCERTAIN: (245, 158, 11),
        }[self]


class BehaviorLabel(str, Enum):
    """2. kilometre taşı (davranış analizi) için genişletilebilir etiket kümesi."""

    RUMINATING = "ruminating"
    GRAZING = "grazing"
    WALKING = "walking"
    SELF_GROOMING = "self_grooming"
    DRINKING = "drinking"
    RESTING = "resting"
    UNKNOWN = "unknown"

    @property
    def display_name(self) -> str:
        return {
            BehaviorLabel.RUMINATING: "Geviş Getiriyor",
            BehaviorLabel.GRAZING: "Otluyor / Yem Yiyor",
            BehaviorLabel.WALKING: "Yürüyor",
            BehaviorLabel.SELF_GROOMING: "Temizleniyor",
            BehaviorLabel.DRINKING: "Su İçiyor",
            BehaviorLabel.RESTING: "Dinleniyor",
            BehaviorLabel.UNKNOWN: "Bilinmiyor",
        }[self]


@dataclass(frozen=True)
class BoundingBox:
    """Piksel koordinatlarında eksen hizalı sınırlayıcı kutu (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0.0

    def clamp(self, frame_width: int, frame_height: int) -> BoundingBox:
        x1 = max(0.0, min(float(frame_width), self.x1))
        y1 = max(0.0, min(float(frame_height), self.y1))
        x2 = max(x1, min(float(frame_width), self.x2))
        y2 = max(y1, min(float(frame_height), self.y2))
        return BoundingBox(x1, y1, x2, y2)

    def expand(self, margin_ratio: float, frame_width: int, frame_height: int) -> BoundingBox:
        dx = self.width * margin_ratio
        dy = self.height * margin_ratio
        return BoundingBox(
            self.x1 - dx,
            self.y1 - dy,
            self.x2 + dx,
            self.y2 + dy,
        ).clamp(frame_width, frame_height)

    def to_int_tuple(self) -> tuple[int, int, int, int]:
        return (round(self.x1), round(self.y1), round(self.x2), round(self.y2))

    def to_xywh(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.to_int_tuple()
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def to_normalized(self, frame_width: int, frame_height: int) -> tuple[float, float, float, float]:
        if frame_width <= 0 or frame_height <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            round(self.x1 / frame_width, 4),
            round(self.y1 / frame_height, 4),
            round(self.x2 / frame_width, 4),
            round(self.y2 / frame_height, 4),
        )

    def iou(self, other: BoundingBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def ios(self, other: BoundingBox) -> float:
        """Intersection over Smaller area (iç içe kutu / kapsama oranı)."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        smaller = min(self.area, other.area)
        return inter / smaller if smaller > 0.0 else 0.0

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def scaled_to(self, src_w: int, src_h: int, dst_w: int, dst_h: int) -> BoundingBox:
        if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0 or (src_w == dst_w and src_h == dst_h):
            return self
        sx = dst_w / src_w
        sy = dst_h / src_h
        return BoundingBox(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
        }


@dataclass(frozen=True)
class Detection:
    """Tespit edilen tek bir hayvan adayının konumu ve güven skoru."""

    bbox: BoundingBox
    confidence: float
    class_name: str = "cow"
    is_manual: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostureClassification:
    """Kalibre edilmiş olasılık dağılımıyla duruş sınıflandırma sonucu (isteğe bağlı not_cow skoru dahil)."""

    label: PostureLabel
    raw_label: PostureLabel
    confidence: float
    probabilities: dict[PostureLabel, float]
    not_cow_prob: float = 0.0

    @property
    def lying_prob(self) -> float:
        return self.probabilities.get(PostureLabel.LYING, 0.0)

    @property
    def standing_prob(self) -> float:
        return self.probabilities.get(PostureLabel.STANDING, 0.0)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label.value,
            "display_name": self.label.display_name,
            "raw_label": self.raw_label.value,
            "confidence": round(self.confidence, 4),
            "probabilities": {k.value: round(v, 4) for k, v in self.probabilities.items()},
        }
        if self.not_cow_prob > 0.0:
            out["not_cow_prob"] = round(self.not_cow_prob, 4)
        return out


@dataclass(frozen=True)
class BehaviorPrediction:
    """Gelecekteki davranış modülü (geviş, otlama, yürüme vb.) çıktısı."""

    label: BehaviorLabel
    confidence: float
    window_frames: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label.value,
            "display_name": self.label.display_name,
            "confidence": round(self.confidence, 4),
            "window_frames": self.window_frames,
        }


@dataclass(frozen=True)
class CowObservation:
    """Bir karede tespit edilip analiz edilmiş tek bir ineğin tam gözlemi."""

    detection: Detection
    posture: PostureClassification
    track_id: int | None = None
    behavior: BehaviorPrediction | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "track_id": self.track_id,
            "bbox": self.detection.bbox.to_dict(),
            "detection_confidence": round(self.detection.confidence, 4),
            "is_manual": self.detection.is_manual,
            "posture": self.posture.to_dict(),
        }
        if self.behavior is not None:
            data["behavior"] = self.behavior.to_dict()
        return data


@dataclass
class FrameAnalysis:
    """Tek bir fotoğraf veya video karesinin eksiksiz analiz sonucu."""

    frame_index: int
    timestamp_sec: float
    width: int
    height: int
    observations: list[CowObservation] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def cow_count(self) -> int:
        return len(self.observations)

    @property
    def lying_count(self) -> int:
        return sum(1 for obs in self.observations if obs.posture.label == PostureLabel.LYING)

    @property
    def standing_count(self) -> int:
        return sum(1 for obs in self.observations if obs.posture.label == PostureLabel.STANDING)

    @property
    def uncertain_count(self) -> int:
        return sum(1 for obs in self.observations if obs.posture.label == PostureLabel.UNCERTAIN)

    @property
    def mean_confidence(self) -> float:
        if not self.observations:
            return 0.0
        return sum(obs.posture.confidence for obs in self.observations) / len(self.observations)

    def scaled_to(self, target_w: int, target_h: int) -> FrameAnalysis:
        """Önizleme çözünürlüğü için kutuları oranlı ölçeklenmiş yeni bir FrameAnalysis döner."""
        if (self.width == target_w and self.height == target_h) or self.width <= 0 or self.height <= 0:
            return self
        scaled_obs: list[CowObservation] = []
        for obs in self.observations:
            new_box = obs.detection.bbox.scaled_to(self.width, self.height, target_w, target_h)
            new_det = Detection(
                bbox=new_box,
                confidence=obs.detection.confidence,
                class_name=obs.detection.class_name,
                is_manual=obs.detection.is_manual,
                metadata=obs.detection.metadata,
            )
            scaled_obs.append(
                CowObservation(
                    detection=new_det,
                    posture=obs.posture,
                    track_id=obs.track_id,
                    behavior=obs.behavior,
                )
            )
        return FrameAnalysis(
            frame_index=self.frame_index,
            timestamp_sec=self.timestamp_sec,
            width=target_w,
            height=target_h,
            observations=scaled_obs,
            inference_ms=self.inference_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "cow_count": self.cow_count,
            "lying_count": self.lying_count,
            "standing_count": self.standing_count,
            "uncertain_count": self.uncertain_count,
            "inference_ms": round(self.inference_ms, 2),
            "observations": [obs.to_dict() for obs in self.observations],
        }


@dataclass(frozen=True)
class TrackSummary:
    """Video boyunca takip edilen tek bir ineğin özet duruş istatistikleri."""

    track_id: int
    first_seen_sec: float
    last_seen_sec: float
    total_frames: int
    lying_frames: int
    standing_frames: int
    uncertain_frames: int
    dominant_posture: PostureLabel
    mean_confidence: float
    transitions: int

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.last_seen_sec - self.first_seen_sec)

    @property
    def lying_ratio(self) -> float:
        return self.lying_frames / self.total_frames if self.total_frames else 0.0

    @property
    def standing_ratio(self) -> float:
        return self.standing_frames / self.total_frames if self.total_frames else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "first_seen_sec": round(self.first_seen_sec, 2),
            "last_seen_sec": round(self.last_seen_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "total_frames": self.total_frames,
            "lying_frames": self.lying_frames,
            "standing_frames": self.standing_frames,
            "uncertain_frames": self.uncertain_frames,
            "lying_ratio": round(self.lying_ratio, 4),
            "standing_ratio": round(self.standing_ratio, 4),
            "dominant_posture": self.dominant_posture.value,
            "dominant_display_name": self.dominant_posture.display_name,
            "mean_confidence": round(self.mean_confidence, 4),
            "transitions": self.transitions,
        }


@dataclass
class MediaAnalysisReport:
    """Bir fotoğraf veya videonun nihai rapor nesnesi."""

    source_path: str
    media_kind: MediaKind
    width: int
    height: int
    fps: float
    total_frames: int
    analyzed_frames: int
    duration_sec: float
    frames: list[FrameAnalysis] = field(default_factory=list)
    track_summaries: list[TrackSummary] = field(default_factory=list)
    model_version: str = "2.3.0"
    annotated_output_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def total_observations(self) -> int:
        return sum(frame.cow_count for frame in self.frames)

    @property
    def total_lying_observations(self) -> int:
        return sum(frame.lying_count for frame in self.frames)

    @property
    def total_standing_observations(self) -> int:
        return sum(frame.standing_count for frame in self.frames)

    @property
    def total_uncertain_observations(self) -> int:
        return sum(frame.uncertain_count for frame in self.frames)

    @property
    def peak_cow_count(self) -> int:
        return max((frame.cow_count for frame in self.frames), default=0)

    @property
    def avg_cow_count(self) -> float:
        return self.total_observations / len(self.frames) if self.frames else 0.0

    @property
    def lying_ratio(self) -> float:
        return self.total_lying_observations / self.total_observations if self.total_observations else 0.0

    @property
    def standing_ratio(self) -> float:
        return self.total_standing_observations / self.total_observations if self.total_observations else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "media_kind": self.media_kind.value,
            "resolution": {"width": self.width, "height": self.height},
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "analyzed_frames": self.analyzed_frames,
            "duration_sec": round(self.duration_sec, 2),
            "model_version": self.model_version,
            "created_at": self.created_at,
            "summary": {
                "peak_cow_count": self.peak_cow_count,
                "avg_cow_count": round(self.avg_cow_count, 2),
                "total_observations": self.total_observations,
                "lying_observations": self.total_lying_observations,
                "standing_observations": self.total_standing_observations,
                "uncertain_observations": self.total_uncertain_observations,
                "lying_ratio": round(self.lying_ratio, 4),
                "standing_ratio": round(self.standing_ratio, 4),
                "unique_tracks": len(self.track_summaries),
            },
            "tracks": [track.to_dict() for track in self.track_summaries],
            "frames": [frame.to_dict() for frame in self.frames],
        }
