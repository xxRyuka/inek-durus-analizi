"""Domain konfigürasyon ve model manifest şemaları."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DetectorSpec:
    path: str
    input_size: int = 640
    cow_class_ids: list[int] = field(default_factory=lambda: [0])
    default_confidence: float = 0.32
    nms_iou: float = 0.50
    nested_ios_threshold: float = 0.80
    confuser_margin: float = 0.08
    architecture: str = "yolo11"


@dataclass
class ClassifierSpec:
    path: str
    input_size: int = 224
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    temperature: float = 1.0
    crop_margin: float = 0.08
    default_review_threshold: float = 0.65
    not_cow_threshold: float = 0.50
    architecture: str = "convnext_tiny"
    class_order: list[str] = field(default_factory=lambda: ["lying", "standing"])


@dataclass
class ModelManifest:
    version: str
    detector: DetectorSpec
    classifier: ClassifierSpec
    classifier_profiles: dict[str, ClassifierSpec] = field(default_factory=dict)
    description: str = ""
    trained_at: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def resolve_classifier_spec(self, profile: str) -> ClassifierSpec:
        key = profile.strip().lower()
        if key in self.classifier_profiles:
            return self.classifier_profiles[key]
        return self.classifier

    def available_profiles(self) -> list[str]:
        if self.classifier_profiles:
            return list(self.classifier_profiles.keys())
        return ["accurate"]

    def default_pipeline_config(self) -> PipelineConfig:
        """Manifest eşiklerinden kalibre edilmiş varsayılan PipelineConfig üretir."""
        return PipelineConfig(
            detection_confidence=self.detector.default_confidence,
            nms_iou=self.detector.nms_iou,
            nested_ios_threshold=self.detector.nested_ios_threshold,
            confuser_margin=self.detector.confuser_margin,
            review_threshold=self.classifier.default_review_threshold,
            not_cow_threshold=self.classifier.not_cow_threshold,
            crop_margin=self.classifier.crop_margin,
        )

    @classmethod
    def from_file(cls, path: Path) -> ModelManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        det_fields = {f.name for f in DetectorSpec.__dataclass_fields__.values()}
        clf_fields = {f.name for f in ClassifierSpec.__dataclass_fields__.values()}
        det = DetectorSpec(**{k: v for k, v in raw["detector"].items() if k in det_fields})
        clf = ClassifierSpec(**{k: v for k, v in raw["classifier"].items() if k in clf_fields})
        profiles: dict[str, ClassifierSpec] = {}
        for pname, pdata in raw.get("classifier_profiles", {}).items():
            profiles[pname] = ClassifierSpec(**{k: v for k, v in pdata.items() if k in clf_fields})
        if "accurate" not in profiles:
            profiles["accurate"] = clf
        return cls(
            version=raw.get("version", "2.2.0"),
            detector=det,
            classifier=clf,
            classifier_profiles=profiles,
            description=raw.get("description", ""),
            trained_at=raw.get("trained_at", ""),
            metrics=raw.get("metrics", {}),
        )

    def to_file(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


@dataclass
class PipelineConfig:
    """Kullanıcı tarafından çalışma zamanında değiştirilebilir analiz ayarları."""

    detection_confidence: float = 0.32
    nms_iou: float = 0.50
    nested_ios_threshold: float = 0.80
    confuser_margin: float = 0.08
    review_threshold: float = 0.65
    not_cow_threshold: float = 0.50
    crop_margin: float = 0.08
    video_sample_fps: float = 5.0
    enable_tracking: bool = True
    enable_reid_tracking: bool = True
    temporal_ema_alpha: float = 0.45
    posture_hysteresis: float = 0.08
    tracker_iou_threshold: float = 0.25
    tracker_max_missed: int = 16
    tracker_min_hits: int = 2
    execution_provider: str = "auto"  # auto | dml | cuda | cpu
    model_profile: str = "accurate"   # accurate | fast
    enable_behavior_module: bool = False  # 2. kilometre taşı hazırlığı
    recent_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
