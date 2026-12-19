"""Arka plan analiz, ön-ısıtma (warm-up), video dışa aktarım ve sıfır-gecikmeli canlı akış iş parçacıkları."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PySide6.QtCore import QThread, Signal

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.events import AnalysisCancelledError, AnalysisProgress, CattleVisionError
from cattle_vision.domain.models import BoundingBox, FrameAnalysis, MediaAnalysisReport

logger = logging.getLogger("cattle_vision.workers")


class WarmUpWorker(QThread):
    """Uygulama açılışında GPU (DirectML/CUDA) gölgelendiricilerini sessizce ön-derler."""

    finished_ms = Signal(float)

    def __init__(self, service: MediaAnalysisService) -> None:
        super().__init__()
        self._service = service

    def run(self) -> None:
        ms = self._service.warm_up()
        self.finished_ms.emit(ms)


class ImageAnalysisWorker(QThread):
    finished_ok = Signal(object, object, object)  # report, raw_frame, annotated_frame
    failed = Signal(str)

    def __init__(
        self,
        service: MediaAnalysisService,
        path: Path,
        manual_rois: Sequence[BoundingBox] | None = None,
        watch_zone: BoundingBox | None = None,
    ) -> None:
        super().__init__()
        self._service = service
        self._path = path
        self._manual_rois = list(manual_rois) if manual_rois else None
        self._watch_zone = watch_zone

    def run(self) -> None:
        try:
            report, raw_frame, annotated = self._service.analyze_image(
                self._path,
                manual_rois=self._manual_rois,
                watch_zone=self._watch_zone,
            )
            self.finished_ok.emit(report, raw_frame, annotated)
        except (CattleVisionError, OSError, ValueError) as exc:
            logger.warning("Fotoğraf analizi başarısız (%s): %s", self._path.name, exc)
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Fotoğraf analizinde beklenmeyen hata")
            self.failed.emit(f"Beklenmeyen hata: {exc}")


class VideoAnalysisWorker(QThread):
    """Tek geçişte videoyu analiz eder ve akıcı oynatma için JPEG önizleme karelerini önbellekler."""

    progress = Signal(object)  # AnalysisProgress
    finished_ok = Signal(object, list)  # MediaAnalysisReport, list[bytes]
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        service: MediaAnalysisService,
        path: Path,
        manual_rois: Sequence[BoundingBox] | None = None,
        watch_zone: BoundingBox | None = None,
        max_preview_frames: int = 450,
    ) -> None:
        super().__init__()
        self._service = service
        self._path = path
        self._manual_rois = list(manual_rois) if manual_rois else None
        self._watch_zone = watch_zone
        self._max_preview_frames = max_preview_frames
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        previews: list[bytes] = []

        def _capture_preview(_analysis: FrameAnalysis, frame: np.ndarray) -> None:
            if len(previews) < self._max_preview_frames:
                previews.append(self._service.encode_preview(frame))
            else:
                previews.append(b"")

        try:
            report = self._service.analyze_video(
                self._path,
                output_video_path=None,
                manual_rois=self._manual_rois,
                watch_zone=self._watch_zone,
                on_progress=lambda p: self.progress.emit(p),
                on_analyzed_frame=_capture_preview,
                is_cancelled=self._cancel_event.is_set,
            )
            self.finished_ok.emit(report, previews)
        except AnalysisCancelledError:
            self.cancelled.emit()
        except (CattleVisionError, OSError, ValueError) as exc:
            logger.warning("Video analizi başarısız (%s): %s", self._path.name, exc)
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Video analizinde beklenmeyen hata")
            self.failed.emit(f"Beklenmeyen hata: {exc}")


class VideoExportWorker(QThread):
    """Kullanıcı talep ettiğinde işaretli MP4 çıktısını arka planda oluşturur."""

    progress = Signal(object)
    finished_ok = Signal(Path)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        service: MediaAnalysisService,
        report: MediaAnalysisReport,
        output_path: Path,
    ) -> None:
        super().__init__()
        self._service = service
        self._report = report
        self._output_path = output_path
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            saved = self._service.export_annotated_video(
                self._report,
                self._output_path,
                on_progress=lambda p: self.progress.emit(p),
                is_cancelled=self._cancel_event.is_set,
            )
            self.finished_ok.emit(saved)
        except AnalysisCancelledError:
            self.cancelled.emit()
        except (CattleVisionError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("MP4 kaydetme hatası")
            self.failed.emit(f"MP4 kaydetme hatası: {exc}")


class BatchAnalysisWorker(QThread):
    progress = Signal(object)  # AnalysisProgress
    item_completed = Signal(int, object)  # index, MediaAnalysisReport
    finished_ok = Signal(list)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        service: MediaAnalysisService,
        paths: Sequence[Path],
        output_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self._service = service
        self._paths = list(paths)
        self._output_dir = output_dir
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        reports = []
        total = len(self._paths)
        try:
            for idx, path in enumerate(self._paths):
                if self._cancel_event.is_set():
                    self.cancelled.emit()
                    return
                self.progress.emit(
                    AnalysisProgress(
                        current=idx,
                        total=total,
                        message=f"İşleniyor ({idx + 1}/{total}): {path.name}",
                    )
                )
                sub_reports = self._service.analyze_batch(
                    [path],
                    output_dir=self._output_dir,
                    is_cancelled=self._cancel_event.is_set,
                )
                if sub_reports:
                    rep = sub_reports[0]
                    reports.append(rep)
                    self.item_completed.emit(idx, rep)
            self.progress.emit(
                AnalysisProgress(current=total, total=total, message=f"{len(reports)} dosya tamamlandı.")
            )
            self.finished_ok.emit(reports)
        except AnalysisCancelledError:
            self.cancelled.emit()
        except (CattleVisionError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Toplu analizde beklenmeyen hata")
            self.failed.emit(f"Beklenmeyen hata: {exc}")


class LiveCameraWorker(QThread):
    """Sıfır-gecikmeli Webcam/RTSP (otomatik yeniden bağlanmalı) veya döngülü ahır simülasyonu yürütür."""

    frame_ready = Signal(object, object, object, float)  # raw_bgr, annotated_bgr, FrameAnalysis, live_fps
    status_changed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        service: MediaAnalysisService,
        source: int | str | Path,
        *,
        loop_video: bool = False,
        max_reconnect_attempts: int = 8,
    ) -> None:
        super().__init__()
        self._service = service
        self._source = source
        self._loop_video = loop_video
        self._max_reconnect_attempts = max_reconnect_attempts
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _sleep_interruptible(self, seconds: float) -> bool:
        steps = max(1, int(seconds / 0.1))
        for _ in range(steps):
            if self._stop_event.is_set():
                return False
            self.msleep(100)
        return not self._stop_event.is_set()

    def run(self) -> None:
        if self._loop_video and isinstance(self._source, Path):
            self._run_video_simulation(self._source)
        else:
            self._run_live_camera(self._source)

    def _run_video_simulation(self, video_path: Path) -> None:
        try:
            with self._service.open_video_reader(video_path) as reader:
                meta = reader.metadata
                self.status_changed.emit(f"Ahır simülasyonu aktif ({video_path.name} · {meta.width}×{meta.height})")
                self._service.pipeline.reset_temporal_state()
                target_dt = 1.0 / max(1.0, min(15.0, meta.fps))
                frame_idx = 0
                start = time.perf_counter()
                last_tick = start
                ema_fps = 0.0

                while not self._stop_event.is_set():
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        reader.read_frame_at(0)
                        self._service.pipeline.reset_temporal_state()
                        continue

                    t0 = time.perf_counter()
                    analysis = self._service.pipeline.analyze_frame(
                        frame,
                        frame_index=frame_idx,
                        timestamp_sec=t0 - start,
                        use_tracking=True,
                        source_fps=meta.fps,
                    )
                    annotated = self._service.render_frame(frame, analysis)
                    dt = max(1e-4, time.perf_counter() - last_tick)
                    last_tick = time.perf_counter()
                    ema_fps = (1.0 / dt) if ema_fps == 0 else 0.8 * ema_fps + 0.2 * (1.0 / dt)
                    self.frame_ready.emit(frame, annotated, analysis, ema_fps)
                    frame_idx += 1

                    rem_ms = int((target_dt - (time.perf_counter() - t0)) * 1000)
                    if rem_ms > 5:
                        self.msleep(rem_ms)
        except (CattleVisionError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Simülasyon akışı hatası")
            self.failed.emit(f"Simülasyon hatası: {exc}")
        finally:
            self.status_changed.emit("Durduruldu")

    def _run_live_camera(self, source: int | str | Path) -> None:
        stream = self._service.open_latest_camera_stream(source if isinstance(source, int) else str(source))
        try:
            w, h, fps = stream.open()
            self.status_changed.emit(f"Bağlandı ({w}×{h} · Sıfır gecikme)")
            self._service.pipeline.reset_temporal_state()
            frame_idx = 0
            last_seq = 0
            start = time.perf_counter()
            last_tick = start
            ema_fps = 0.0

            while not self._stop_event.is_set():
                has_new, frame, last_seq, failures = stream.read_latest(last_seq)
                if failures >= 25:
                    reconnected = False
                    for attempt in range(1, self._max_reconnect_attempts + 1):
                        if self._stop_event.is_set():
                            break
                        backoff = min(8.0, float(2 ** min(3, attempt - 1)))
                        self.status_changed.emit(
                            f"Bağlantı koptu, yeniden bağlanılıyor ({attempt}/{self._max_reconnect_attempts})…"
                        )
                        logger.warning(
                            "Canlı akış koptu (%s), %.0fs sonra yeniden bağlanılacak (%d/%d)",
                            source,
                            backoff,
                            attempt,
                            self._max_reconnect_attempts,
                        )
                        if not self._sleep_interruptible(backoff):
                            break
                        try:
                            w, h, fps = stream.reconnect()
                            last_seq = 0
                            self._service.pipeline.reset_temporal_state()
                            self.status_changed.emit(f"Yeniden bağlandı ({w}×{h})")
                            logger.info("Canlı akış yeniden bağlandı (%s)", source)
                            reconnected = True
                            break
                        except Exception:
                            continue

                    if not reconnected:
                        if not self._stop_event.is_set():
                            self.failed.emit(
                                "Kamera/RTSP bağlantısı koptu ve yeniden bağlanılamadı. Ağ veya akış adresini kontrol edin."
                            )
                        break
                    continue

                if not has_new or frame is None:
                    self.msleep(15)
                    continue

                now = time.perf_counter()
                analysis = self._service.pipeline.analyze_frame(
                    frame,
                    frame_index=frame_idx,
                    timestamp_sec=now - start,
                    use_tracking=True,
                    source_fps=fps,
                )
                annotated = self._service.render_frame(frame, analysis)
                dt = max(1e-4, time.perf_counter() - last_tick)
                last_tick = time.perf_counter()
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0 else 0.8 * ema_fps + 0.2 * inst_fps
                self.frame_ready.emit(frame, annotated, analysis, ema_fps)
                frame_idx += 1
        except (CattleVisionError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Canlı kamera akışı hatası")
            self.failed.emit(f"Kamera hatası: {exc}")
        finally:
            stream.close()
            self.status_changed.emit("Durduruldu")
