"""OpenCV + ONNX Runtime tabanlı MediaGateway adaptörü (Application katmanını altyapıdan izole eder)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from cattle_vision.domain.models import MediaAnalysisReport
from cattle_vision.infrastructure.inference.onnx_runtime import available_providers
from cattle_vision.infrastructure.media.video_io import (
    CameraStream,
    LatestFrameStream,
    VideoReader,
    VideoWriterSink,
    decode_preview_jpeg,
    encode_preview_jpeg,
    read_image_bgr,
    write_image_png,
)
from cattle_vision.infrastructure.persistence.exporters import export_batch_summary_csv


class OpenCvMediaGateway:
    """MediaGateway portunun somut OpenCV / dosya sistemi uygulaması."""

    def read_image(self, path: Path) -> np.ndarray:
        return read_image_bgr(path)

    def write_image_png(self, frame: np.ndarray, output_path: Path) -> Path:
        return write_image_png(frame, output_path)

    def encode_preview_jpeg(self, frame: np.ndarray, max_width: int = 960, quality: int = 84) -> bytes:
        return encode_preview_jpeg(frame, max_width=max_width, quality=quality)

    def decode_preview_jpeg(self, data: bytes) -> np.ndarray | None:
        return decode_preview_jpeg(data)

    def open_video_reader(self, path: Path) -> VideoReader:
        return VideoReader(path)

    def create_video_writer(self, output_path: Path, fps: float, width: int, height: int) -> VideoWriterSink:
        return VideoWriterSink(output_path, fps, width, height)

    def open_camera_stream(self, source: int | str) -> CameraStream:
        return CameraStream(source)

    def open_latest_camera_stream(self, source: int | str) -> LatestFrameStream:
        return LatestFrameStream(source)

    def export_batch_summary_csv(
        self,
        reports: Sequence[MediaAnalysisReport],
        output_path: Path,
    ) -> Path:
        return export_batch_summary_csv(reports, output_path)

    def available_execution_providers(self) -> list[str]:
        return available_providers()
