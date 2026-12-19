"""Composition Root — Manifest, profil ve sağlayıcı ayarlarına göre tüm bağımlılıkları birbirine bağlar."""

from __future__ import annotations

import sys
from pathlib import Path

from cattle_vision.application.pipeline import AnalysisPipeline
from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.core.interfaces import (
    BehaviorAnalyzer,
    CowDetector,
    PostureClassifier,
    ReportExporter,
)
from cattle_vision.core.registry import ComponentRegistry
from cattle_vision.domain.config import ModelManifest, PipelineConfig
from cattle_vision.domain.events import ModelLoadError
from cattle_vision.infrastructure.inference.posture_onnx import OnnxPostureClassifier
from cattle_vision.infrastructure.inference.yolo_detector import YoloOnnxDetector
from cattle_vision.infrastructure.media.gateway import OpenCvMediaGateway
from cattle_vision.infrastructure.media.renderer import PillowFrameRenderer
from cattle_vision.infrastructure.persistence.exporters import (
    CsvReportExporter,
    JsonReportExporter,
)
from cattle_vision.infrastructure.persistence.feedback_store import FeedbackStore
from cattle_vision.infrastructure.tracking.byte_reid_tracker import ByteReIdTracker


def resolve_project_root() -> Path:
    """Kaynak koddan veya PyInstaller paketinden çalışma kök dizinini çözer."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parents[3]


def default_manifest_path() -> Path:
    return resolve_project_root() / "models" / "manifest.json"


def build_default_registries() -> tuple[
    ComponentRegistry[CowDetector],
    ComponentRegistry[PostureClassifier],
    ComponentRegistry[BehaviorAnalyzer],
    ComponentRegistry[ReportExporter],
]:
    detectors: ComponentRegistry[CowDetector] = ComponentRegistry("detector")
    detectors.register("yolo11", YoloOnnxDetector)
    detectors.register("yolo8", YoloOnnxDetector)
    detectors.register("yolov8", YoloOnnxDetector)
    detectors.register("yolo", YoloOnnxDetector)

    classifiers: ComponentRegistry[PostureClassifier] = ComponentRegistry("classifier")
    classifiers.register("onnx", OnnxPostureClassifier)
    classifiers.register("convnext_tiny", OnnxPostureClassifier)
    classifiers.register("mobilenetv3_large_100", OnnxPostureClassifier)
    classifiers.register("efficientnet_b0", OnnxPostureClassifier)
    classifiers.register("resnet34", OnnxPostureClassifier)

    behaviors: ComponentRegistry[BehaviorAnalyzer] = ComponentRegistry("behavior_analyzer")

    exporters: ComponentRegistry[ReportExporter] = ComponentRegistry("exporter")
    exporters.register("json", JsonReportExporter)
    exporters.register("csv", CsvReportExporter)

    return detectors, classifiers, behaviors, exporters


def _build_models_for_config(
    manifest_path: Path,
    config: PipelineConfig,
    detectors: ComponentRegistry[CowDetector],
    classifiers: ComponentRegistry[PostureClassifier],
) -> tuple[CowDetector, PostureClassifier, ModelManifest]:
    manifest = ModelManifest.from_file(manifest_path)
    clf_spec = manifest.resolve_classifier_spec(config.model_profile)

    det_key = manifest.detector.architecture if manifest.detector.architecture in detectors else "yolo"
    clf_key = clf_spec.architecture if clf_spec.architecture in classifiers else "onnx"

    detector = detectors.create(
        det_key,
        manifest_path.parent / manifest.detector.path,
        manifest.detector,
        config.execution_provider,
    )
    classifier = classifiers.create(
        clf_key,
        manifest_path.parent / clf_spec.path,
        clf_spec,
        config.execution_provider,
    )
    return detector, classifier, manifest


def default_config_for_manifest(manifest: ModelManifest) -> PipelineConfig:
    """Manifest içindeki kalibre edilmiş varsayılan eşiklerle başlangıç PipelineConfig üretir."""
    return manifest.default_pipeline_config()


def create_analysis_service(
    manifest_path: Path | None = None,
    config: PipelineConfig | None = None,
    feedback_dir: Path | None = None,
) -> tuple[MediaAnalysisService, ModelManifest]:
    """Model manifestini okur ve tam yapılandırılmış MediaAnalysisService üretir."""
    path = manifest_path or default_manifest_path()
    if not path.is_file():
        raise ModelLoadError(
            f"Model manifest dosyası bulunamadı: {path}. "
            "Önce eğitim/dışa aktarım adımını çalıştırın."
        )

    manifest = ModelManifest.from_file(path)
    runtime_config = config or default_config_for_manifest(manifest)

    detectors, classifiers, _behaviors, exporters = build_default_registries()
    detector, classifier, manifest = _build_models_for_config(path, runtime_config, detectors, classifiers)

    tracker = ByteReIdTracker(
        iou_threshold=runtime_config.tracker_iou_threshold,
        max_missed=runtime_config.tracker_max_missed,
        use_reid=runtime_config.enable_reid_tracking,
        min_hits=runtime_config.tracker_min_hits,
    )
    pipeline = AnalysisPipeline(
        detector=detector,
        classifier=classifier,
        tracker=tracker,
        behavior_analyzer=None,
        config=runtime_config,
        model_version=manifest.version,
    )
    renderer = PillowFrameRenderer()

    def _reload(new_cfg: PipelineConfig):
        return _build_models_for_config(path, new_cfg, detectors, classifiers)

    service = MediaAnalysisService(
        pipeline=pipeline,
        renderer=renderer,
        exporters=exporters,
        media=OpenCvMediaGateway(),
        feedback_store=FeedbackStore(feedback_dir),
        project_root=resolve_project_root(),
        model_reloader=_reload,
    )
    return service, manifest
