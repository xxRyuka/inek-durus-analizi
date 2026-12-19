"""Çekirdek soyutlama katmanı (Ports / Protocols).

Application ve UI katmanları yalnızca bu soyut arayüzlerle konuşur;
ONNX, PyTorch, OpenCV, Qt veya dosya sistemi adaptörlerinin iç detaylarını bilmez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.events import AnalysisProgress
from cattle_vision.domain.models import (
    BehaviorPrediction,
    CowObservation,
    Detection,
    FrameAnalysis,
    MediaAnalysisReport,
    PostureClassification,
)

# Ham BGR görüntü matrisi için kütüphaneden bağımsız tip takma adı (numpy.ndarray)
FrameArray = Any
ProgressCallback = Callable[[AnalysisProgress], None]
CancelCheck = Callable[[], bool]


@runtime_checkable
class CowDetector(Protocol):
    """Tek bir karede sığırları tespit eden soyut dedektör portu."""

    @property
    def name(self) -> str: ...

    def detect(self, frame: FrameArray, confidence_threshold: float | None = None) -> list[Detection]: ...


@runtime_checkable
class PostureClassifier(Protocol):
    """Kırpılmış sığır görüntülerini duruş sınıflarına ayıran soyut sınıflandırıcı portu."""

    @property
    def name(self) -> str: ...

    def classify_batch(
        self,
        crops: Sequence[FrameArray],
        review_threshold: float | None = None,
    ) -> list[PostureClassification]: ...


@runtime_checkable
class BehaviorAnalyzer(Protocol):
    """2. kilometre taşı genişleme noktası: Takip edilen bir ineğin zaman içi davranışını analiz eder."""

    @property
    def name(self) -> str: ...

    def analyze_track(
        self,
        track_id: int,
        recent_crops: Sequence[FrameArray],
        fps: float,
    ) -> BehaviorPrediction | None: ...

    def reset(self) -> None: ...


@runtime_checkable
class ObjectTracker(Protocol):
    """Video kareleri arasında tespit edilen ineklere kalıcı kimlik (track_id) atayan soyut takipçi portu."""

    def reset(self) -> None: ...

    def update(self, detections: Sequence[Detection], frame_index: int) -> list[tuple[int, Detection]]: ...


@runtime_checkable
class FrameRenderer(Protocol):
    """Analiz sonucunu görüntü karesi üzerine görselleştiren soyut çizici portu."""

    def render(
        self,
        frame: FrameArray,
        analysis: FrameAnalysis,
        selected_track_id: int | None = None,
    ) -> FrameArray: ...


@runtime_checkable
class ReportExporter(Protocol):
    """Analiz raporunu JSON/CSV gibi bir dış formata aktaran soyut dışa aktarıcı portu."""

    @property
    def format_name(self) -> str: ...

    @property
    def file_extension(self) -> str: ...

    def export(self, report: MediaAnalysisReport, output_path: Path) -> Path: ...


@runtime_checkable
class FeedbackRepository(Protocol):
    """Aktif öğrenme için kullanıcı etiket düzeltmelerini saklayan soyut depo portu."""

    @property
    def base_dir(self) -> Path: ...

    def save_correction(
        self,
        frame_bgr: FrameArray,
        observation: CowObservation,
        corrected_label: str,
        source_name: str,
    ) -> Path: ...

    def undo_last(self) -> bool: ...

    def count_entries(self) -> int: ...

    def list_entries(self) -> list[dict[str, Any]]: ...


@runtime_checkable
class ConfigRepository(Protocol):
    """Kullanıcı çalışma zamanı ayarlarını kalıcı saklayan soyut depo portu."""

    def load(self, defaults: PipelineConfig | None = None) -> PipelineConfig: ...

    def save(self, config: PipelineConfig) -> Path: ...


@runtime_checkable
class MediaGateway(Protocol):
    """Fotoğraf, video, canlı akış, toplu CSV ve donanım sağlayıcı sorgularını soyutlayan medya geçidi portu."""

    def read_image(self, path: Path) -> FrameArray: ...

    def write_image_png(self, frame: FrameArray, output_path: Path) -> Path: ...

    def encode_preview_jpeg(self, frame: FrameArray, max_width: int = 960, quality: int = 84) -> bytes: ...

    def decode_preview_jpeg(self, data: bytes) -> FrameArray | None: ...

    def open_video_reader(self, path: Path) -> Any: ...

    def create_video_writer(self, output_path: Path, fps: float, width: int, height: int) -> Any: ...

    def open_camera_stream(self, source: int | str) -> Any: ...

    def open_latest_camera_stream(self, source: int | str) -> Any: ...

    def export_batch_summary_csv(
        self, reports: Sequence[MediaAnalysisReport], output_path: Path
    ) -> Path: ...

    def available_execution_providers(self) -> list[str]: ...
