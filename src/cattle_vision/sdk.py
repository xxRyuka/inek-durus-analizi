"""Harici sistemler (ör. Sürü Yönetim Sistemi) için temiz, bağımsız Python entegrasyon SDK'sı."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cattle_vision.application.factory import create_analysis_service
from cattle_vision.domain.config import ModelManifest, PipelineConfig
from cattle_vision.domain.models import BoundingBox, FrameAnalysis, MediaAnalysisReport


class CattleVisionEngine:
    """Sürü yönetim sistemleri veya servislerden 3 satırda çağrılabilen kararlı motor cephesi.

    Örnek:
        engine = CattleVisionEngine(profile="fast", provider="auto")
        report = engine.analyze_image("ahir.jpg")
        print(report.to_dict()["summary"])
    """

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        *,
        profile: str = "accurate",
        provider: str = "auto",
        detection_confidence: float = 0.32,
        review_threshold: float = 0.65,
    ) -> None:
        cfg = PipelineConfig(
            model_profile=profile,
            execution_provider=provider,
            detection_confidence=detection_confidence,
            review_threshold=review_threshold,
        )
        mpath = Path(manifest_path) if manifest_path is not None else None
        self._service, self._manifest = create_analysis_service(manifest_path=mpath, config=cfg)

    @property
    def manifest(self) -> ModelManifest:
        return self._manifest

    @property
    def active_models(self) -> dict[str, str]:
        return {
            "version": self._manifest.version,
            "detector": self._service.pipeline.detector_name,
            "classifier": self._service.pipeline.classifier_name,
        }

    def warm_up(self) -> None:
        """GPU / ONNX derleme gecikmesini önlemek için modelleri önceden ısıtır."""
        self._service.warm_up()

    def analyze_frame(
        self,
        frame_bgr: Any,
        *,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        use_tracking: bool = False,
        watch_zone: BoundingBox | None = None,
    ) -> FrameAnalysis:
        return self._service.pipeline.analyze_frame(
            frame_bgr,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            use_tracking=use_tracking,
            watch_zone=watch_zone,
        )

    def analyze_image(
        self,
        image_path: str | Path,
        *,
        output_image_path: str | Path | None = None,
        watch_zone: BoundingBox | None = None,
    ) -> MediaAnalysisReport:
        out = Path(output_image_path) if output_image_path else None
        report, _, _ = self._service.analyze_image(
            Path(image_path),
            output_image_path=out,
            watch_zone=watch_zone,
        )
        return report

    def analyze_video(
        self,
        video_path: str | Path,
        *,
        output_video_path: str | Path | None = None,
        sample_fps: float = 5.0,
        watch_zone: BoundingBox | None = None,
    ) -> MediaAnalysisReport:
        cfg = PipelineConfig(**self._service.config.to_dict())
        cfg.video_sample_fps = sample_fps
        self._service.update_config(cfg)
        out = Path(output_video_path) if output_video_path else None
        return self._service.analyze_video(
            Path(video_path),
            output_video_path=out,
            watch_zone=watch_zone,
        )

    def export_report(
        self,
        report: MediaAnalysisReport,
        output_path: str | Path,
        *,
        format_name: str = "json",
    ) -> Path:
        """Raporu JSON veya CSV olarak dışa aktarır."""
        return self._service.export_report(report, Path(output_path), format_name=format_name)

    def reset_tracking(self) -> None:
        self._service.pipeline.reset_temporal_state()
