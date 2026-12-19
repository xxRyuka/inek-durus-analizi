"""Üst düzey uygulama servisi — UI ve CLI için tamamen izole Application Facade (0 altyapı bağımlılığı)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from cattle_vision.application.pipeline import (
    AnalysisPipeline,
    build_track_summaries,
    reapply_review_threshold,
)
from cattle_vision.core.interfaces import (
    CancelCheck,
    FeedbackRepository,
    FrameArray,
    FrameRenderer,
    MediaGateway,
    ProgressCallback,
    ReportExporter,
)
from cattle_vision.core.registry import ComponentRegistry
from cattle_vision.domain.config import ModelManifest, PipelineConfig
from cattle_vision.domain.events import AnalysisCancelledError, AnalysisProgress, MediaIOError
from cattle_vision.domain.models import (
    BoundingBox,
    CowObservation,
    FrameAnalysis,
    MediaAnalysisReport,
    MediaKind,
    PostureLabel,
    is_image_path,
    is_supported_media_path,
    is_video_path,
)

logger = logging.getLogger("cattle_vision.service")
AnalyzedFrameCallback = Callable[[FrameAnalysis, FrameArray], None]
ModelReloader = Callable[[PipelineConfig], tuple[object, object, ModelManifest]]


class MediaAnalysisService:
    """UI, CLI ve SDK için tek başvuru noktası — yalnızca Domain ve Core portlarıyla konuşur."""

    def __init__(
        self,
        pipeline: AnalysisPipeline,
        renderer: FrameRenderer,
        exporters: ComponentRegistry[ReportExporter],
        media: MediaGateway,
        feedback_store: FeedbackRepository,
        project_root: Path,
        model_reloader: ModelReloader | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._renderer = renderer
        self._exporters = exporters
        self._media = media
        self._feedback = feedback_store
        self._project_root = project_root
        self._model_reloader = model_reloader

    @property
    def pipeline(self) -> AnalysisPipeline:
        return self._pipeline

    @property
    def config(self) -> PipelineConfig:
        return self._pipeline.config

    @property
    def project_root(self) -> Path:
        return self._project_root

    def update_config(self, config: PipelineConfig) -> None:
        self._pipeline.update_config(config)

    def warm_up(self) -> float:
        """DirectML/CUDA GPU gölgelendiricilerini sessizce ön-derler (ilk kare soğuk gecikmesini giderir)."""
        t0 = time.perf_counter()
        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
        roi = BoundingBox(32.0, 32.0, 224.0, 224.0)
        try:
            self._pipeline.analyze_frame(dummy, use_tracking=False)
            self._pipeline.analyze_frame(dummy, manual_rois=[roi], use_tracking=False)
        except Exception as exc:
            logger.debug("Warm-up atlandı: %s", exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("Model ön-ısıtma tamamlandı (%.0f ms, %s)", elapsed_ms, self.active_execution_provider())
        return elapsed_ms

    def reload_models(self, config: PipelineConfig) -> ModelManifest | None:
        """Profil (fast/accurate) veya donanım sağlayıcısı (dml/cpu) değiştiğinde modelleri canlı yeniler."""
        self._pipeline.update_config(config)
        if self._model_reloader is None:
            return None
        logger.info(
            "Modeller canlı yeniden yükleniyor (profil=%s, sağlayıcı=%s)",
            config.model_profile,
            config.execution_provider,
        )
        detector, classifier, manifest = self._model_reloader(config)
        self._pipeline.swap_models(detector, classifier, model_version=manifest.version)  # type: ignore[arg-type]
        return manifest

    @staticmethod
    def reapply_review_threshold(report: MediaAnalysisReport, review_threshold: float) -> MediaAnalysisReport:
        return reapply_review_threshold(report, review_threshold)

    # Medya yardımcı cephesi (Domain kuralları + MediaGateway portu)
    @staticmethod
    def is_image_file(path: Path) -> bool:
        return is_image_path(path)

    @staticmethod
    def is_video_file(path: Path) -> bool:
        return is_video_path(path)

    @staticmethod
    def is_supported_media(path: Path) -> bool:
        return is_supported_media_path(path)

    @staticmethod
    def list_sibling_media(path: Path) -> list[Path]:
        parent = path.parent
        if not parent.is_dir():
            return [path] if path.is_file() else []
        return sorted(p for p in parent.iterdir() if p.is_file() and is_supported_media_path(p))

    def save_image(self, frame: FrameArray, output_path: Path) -> Path:
        return self._media.write_image_png(frame, output_path)

    def encode_preview(self, frame: FrameArray, max_width: int = 960) -> bytes:
        return self._media.encode_preview_jpeg(frame, max_width=max_width)

    def decode_preview(self, data: bytes) -> FrameArray | None:
        return self._media.decode_preview_jpeg(data)

    def open_video_reader(self, path: Path) -> Any:
        return self._media.open_video_reader(path)

    def open_camera_stream(self, source: int | str) -> Any:
        return self._media.open_camera_stream(source)

    def open_latest_camera_stream(self, source: int | str) -> Any:
        return self._media.open_latest_camera_stream(source)

    @staticmethod
    def crop_observation(frame: FrameArray, obs: CowObservation, margin: float = 0.10) -> FrameArray:
        h, w = int(frame.shape[0]), int(frame.shape[1])
        box = obs.detection.bbox.expand(margin, w, h)
        x1, y1, x2, y2 = box.to_int_tuple()
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        return crop if crop.size > 0 else frame

    def save_feedback_correction(
        self,
        raw_frame: FrameArray,
        observation: CowObservation,
        corrected_label: str,
        source_name: str,
    ) -> Path:
        saved = self._feedback.save_correction(raw_frame, observation, corrected_label, source_name)
        logger.info("Kullanıcı geri bildirimi kaydedildi: %s -> %s", source_name, corrected_label)
        return saved

    def undo_last_feedback(self) -> bool:
        ok = self._feedback.undo_last()
        if ok:
            logger.info("Son kullanıcı geri bildirimi geri alındı.")
        return ok

    def feedback_count(self) -> int:
        return self._feedback.count_entries()

    def feedback_dir(self) -> Path:
        self._feedback.base_dir.mkdir(parents=True, exist_ok=True)
        return self._feedback.base_dir

    def available_execution_providers(self) -> list[str]:
        return self._media.available_execution_providers()

    def active_execution_provider(self) -> str:
        return self._pipeline.active_provider

    def render_frame(
        self,
        frame: FrameArray,
        analysis: FrameAnalysis,
        selected_track_id: int | None = None,
        filter_label: PostureLabel | None = None,
    ) -> FrameArray:
        if filter_label is not None:
            filtered = FrameAnalysis(
                frame_index=analysis.frame_index,
                timestamp_sec=analysis.timestamp_sec,
                width=analysis.width,
                height=analysis.height,
                observations=[o for o in analysis.observations if o.posture.label == filter_label],
                inference_ms=analysis.inference_ms,
            )
            return self._renderer.render(frame, filtered, selected_track_id=selected_track_id)
        return self._renderer.render(frame, analysis, selected_track_id=selected_track_id)

    def load_image(self, path: Path) -> FrameArray:
        return self._media.read_image(path)

    def analyze_image(
        self,
        path: Path,
        *,
        manual_rois: Sequence[BoundingBox] | None = None,
        watch_zone: BoundingBox | None = None,
        output_image_path: Path | None = None,
    ) -> tuple[MediaAnalysisReport, FrameArray, FrameArray]:
        frame = self._media.read_image(path)
        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        analysis = self._pipeline.analyze_frame(
            frame,
            frame_index=0,
            timestamp_sec=0.0,
            manual_rois=manual_rois,
            watch_zone=watch_zone,
            use_tracking=False,
        )
        annotated = self._renderer.render(frame, analysis)
        saved_path: str | None = None
        if output_image_path is not None:
            saved_path = str(self._media.write_image_png(annotated, output_image_path))

        report = MediaAnalysisReport(
            source_path=str(path),
            media_kind=MediaKind.IMAGE,
            width=frame_w,
            height=frame_h,
            fps=0.0,
            total_frames=1,
            analyzed_frames=1,
            duration_sec=0.0,
            frames=[analysis],
            track_summaries=build_track_summaries([analysis]),
            model_version=self._pipeline.model_version,
            annotated_output_path=saved_path,
        )
        return report, frame, annotated

    def analyze_video(
        self,
        path: Path,
        *,
        output_video_path: Path | None = None,
        manual_rois: Sequence[BoundingBox] | None = None,
        watch_zone: BoundingBox | None = None,
        on_progress: ProgressCallback | None = None,
        on_analyzed_frame: AnalyzedFrameCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> MediaAnalysisReport:
        if output_video_path is not None:
            if output_video_path.suffix.lower() != ".mp4":
                raise MediaIOError("Video çıktısı .mp4 uzantılı olmalıdır.")
            if output_video_path.resolve() == path.resolve():
                raise MediaIOError("Çıktı video yolu girdi dosyasıyla aynı olamaz.")

        self._pipeline.reset_temporal_state()
        sample_fps = float(self._pipeline.config.video_sample_fps)

        with self._media.open_video_reader(path) as reader:
            meta = reader.metadata
            stride = 1
            if sample_fps > 0 and meta.fps > sample_fps:
                stride = max(1, int(round(meta.fps / sample_fps)))
            effective_fps = meta.fps / stride

            writer: Any = None
            if output_video_path is not None:
                writer = self._media.create_video_writer(output_video_path, meta.fps, meta.width, meta.height)
                writer.open()

            analyzed_frames: list[FrameAnalysis] = []
            last_analysis: FrameAnalysis | None = None
            frame_idx = 0
            started = time.perf_counter()

            try:
                while True:
                    if is_cancelled and is_cancelled():
                        raise AnalysisCancelledError("Video analizi kullanıcı tarafından iptal edildi.")

                    ok, frame = reader.read()
                    if not ok or frame is None:
                        break

                    timestamp = frame_idx / meta.fps if meta.fps > 0 else 0.0
                    should_analyze = (frame_idx % stride == 0) or last_analysis is None
                    if should_analyze:
                        current_analysis = self._pipeline.analyze_frame(
                            frame,
                            frame_index=frame_idx,
                            timestamp_sec=timestamp,
                            manual_rois=manual_rois,
                            watch_zone=watch_zone,
                            use_tracking=True,
                            source_fps=effective_fps,
                        )
                        analyzed_frames.append(current_analysis)
                        last_analysis = current_analysis
                        if on_analyzed_frame is not None:
                            on_analyzed_frame(current_analysis, frame)
                    else:
                        current_analysis = last_analysis

                    if writer is not None and current_analysis is not None:
                        rendered = self._renderer.render(frame, current_analysis)
                        writer.write(rendered)

                    frame_idx += 1
                    if on_progress and (frame_idx == 1 or frame_idx % max(1, stride * 2) == 0):
                        elapsed = max(1e-4, time.perf_counter() - started)
                        on_progress(
                            AnalysisProgress(
                                current=frame_idx,
                                total=meta.frame_count,
                                message=f"Analiz ediliyor ({frame_idx}/{meta.frame_count or '?'})",
                                fps=frame_idx / elapsed,
                            )
                        )

                if is_cancelled and is_cancelled():
                    raise AnalysisCancelledError("Video analizi kullanıcı tarafından iptal edildi.")

                saved_video: str | None = None
                if writer is not None:
                    saved_video = str(writer.commit())
            except Exception:
                if writer is not None:
                    writer.abort()
                raise

        if on_progress:
            on_progress(
                AnalysisProgress(
                    current=frame_idx,
                    total=frame_idx,
                    message="Video analizi tamamlandı.",
                )
            )

        duration = frame_idx / meta.fps if meta.fps > 0 else 0.0
        return MediaAnalysisReport(
            source_path=str(path),
            media_kind=MediaKind.VIDEO,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            total_frames=frame_idx,
            analyzed_frames=len(analyzed_frames),
            duration_sec=duration,
            frames=analyzed_frames,
            track_summaries=build_track_summaries(analyzed_frames),
            model_version=self._pipeline.model_version,
            annotated_output_path=saved_video,
        )

    def export_annotated_video(
        self,
        report: MediaAnalysisReport,
        output_video_path: Path,
        *,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> Path:
        source_path = Path(report.source_path)
        if output_video_path.suffix.lower() != ".mp4":
            raise MediaIOError("Video çıktısı .mp4 uzantılı olmalıdır.")
        if output_video_path.resolve() == source_path.resolve():
            raise MediaIOError("Çıktı video yolu girdi dosyasıyla aynı olamaz.")

        by_index = {fr.frame_index: fr for fr in report.frames}
        last_analysis: FrameAnalysis | None = report.frames[0] if report.frames else None

        with self._media.open_video_reader(source_path) as reader:
            meta = reader.metadata
            writer = self._media.create_video_writer(output_video_path, meta.fps, meta.width, meta.height)
            writer.open()
            frame_idx = 0
            started = time.perf_counter()
            try:
                while True:
                    if is_cancelled and is_cancelled():
                        raise AnalysisCancelledError("Video dışa aktarma iptal edildi.")
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        break
                    if frame_idx in by_index:
                        last_analysis = by_index[frame_idx]
                    rendered = (
                        self._renderer.render(frame, last_analysis)
                        if last_analysis is not None
                        else frame
                    )
                    writer.write(rendered)
                    frame_idx += 1
                    if on_progress and (frame_idx == 1 or frame_idx % 10 == 0):
                        elapsed = max(1e-4, time.perf_counter() - started)
                        on_progress(
                            AnalysisProgress(
                                current=frame_idx,
                                total=meta.frame_count or report.total_frames,
                                message=f"MP4 kaydediliyor ({frame_idx}/{meta.frame_count or report.total_frames})",
                                fps=frame_idx / elapsed,
                            )
                        )
                saved = writer.commit()
            except Exception:
                writer.abort()
                raise

        if on_progress:
            on_progress(AnalysisProgress(current=frame_idx, total=frame_idx, message="MP4 kaydedildi."))
        return saved

    def analyze_batch(
        self,
        paths: Sequence[Path],
        *,
        output_dir: Path | None = None,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> list[MediaAnalysisReport]:
        valid_paths = [p for p in paths if is_supported_media_path(p)]
        total = len(valid_paths)
        reports: list[MediaAnalysisReport] = []

        for idx, path in enumerate(valid_paths, start=1):
            if is_cancelled and is_cancelled():
                raise AnalysisCancelledError("Toplu analiz kullanıcı tarafından iptal edildi.")

            if on_progress:
                on_progress(
                    AnalysisProgress(
                        current=idx - 1,
                        total=total,
                        message=f"İşleniyor ({idx}/{total}): {path.name}",
                    )
                )

            if is_image_path(path):
                out_img = (output_dir / f"{path.stem}_analiz.png") if output_dir else None
                report, _, _ = self.analyze_image(path, output_image_path=out_img)
            else:
                out_vid = (output_dir / f"{path.stem}_analiz.mp4") if output_dir else None
                report = self.analyze_video(path, output_video_path=out_vid, is_cancelled=is_cancelled)
            reports.append(report)

        if on_progress:
            on_progress(
                AnalysisProgress(
                    current=total,
                    total=total,
                    message=f"{total} dosya tamamlandı.",
                )
            )
        return reports

    def export_report(
        self,
        report: MediaAnalysisReport,
        output_path: Path,
        format_name: str = "json",
    ) -> Path:
        exporter = self._exporters.create(format_name)
        return exporter.export(report, output_path)

    def export_batch_csv(
        self,
        reports: Sequence[MediaAnalysisReport],
        output_path: Path,
    ) -> Path:
        return self._media.export_batch_summary_csv(reports, output_path)

    def available_export_formats(self) -> list[str]:
        return self._exporters.names()
