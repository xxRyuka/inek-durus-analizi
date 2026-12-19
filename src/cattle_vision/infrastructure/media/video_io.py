"""Unicode yol güvenli fotoğraf, video ve canlı kamera okuma/yazma adaptörleri."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cattle_vision.domain.events import MediaIOError
from cattle_vision.domain.models import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    is_image_path,
    is_video_path,
)


def read_image_bgr(path: Path) -> np.ndarray:
    if not path.is_file():
        raise MediaIOError(f"Görüntü dosyası bulunamadı: {path}")
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except OSError as exc:
        raise MediaIOError(f"Görüntü okunamadı ({path.name}): {exc}") from exc
    if image is None or image.size == 0:
        raise MediaIOError(f"Görüntü çözümlenemedi: {path.name}")
    return image


def write_image_png(image: np.ndarray, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise MediaIOError(f"PNG çıktısı kodlanamadı: {output_path.name}")
    with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".png", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_bytes(encoded.tobytes())
        staged.replace(output_path)
    finally:
        staged.unlink(missing_ok=True)
    return output_path


def encode_preview_jpeg(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 84) -> bytes:
    """Video oynatıcı veya HTML rapor için hafif JPEG önizleme baytı üretir."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame_bgr = cv2.resize(
            frame_bgr, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def decode_preview_jpeg(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 and self.frame_count > 0 else 0.0


class VideoReader:
    """Türkçe/Unicode dosya yollarını destekleyen güvenli OpenCV video okuyucu."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._capture: cv2.VideoCapture | None = None
        self._meta: VideoMetadata | None = None

    def open(self) -> VideoMetadata:
        if not self._path.is_file():
            raise MediaIOError(f"Video dosyası bulunamadı: {self._path}")
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened() and not str(self._path).isascii():
            cap.release()
            self._temp_dir = tempfile.TemporaryDirectory(prefix="cattle-video-in-")
            staged = Path(self._temp_dir.name) / f"input{self._path.suffix}"
            shutil.copyfile(self._path, staged)
            cap = cv2.VideoCapture(str(staged))

        if not cap.isOpened():
            cap.release()
            self.close()
            raise MediaIOError(f"Video açılamadı: {self._path.name}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0

        if width <= 0 or height <= 0:
            ok, first = cap.read()
            if not ok or first is None:
                cap.release()
                self.close()
                raise MediaIOError(f"Video karesi okunamadı: {self._path.name}")
            height, width = first.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self._capture = cap
        self._meta = VideoMetadata(width=width, height=height, fps=fps, frame_count=frame_count)
        return self._meta

    @property
    def metadata(self) -> VideoMetadata:
        if self._meta is None:
            return self.open()
        return self._meta

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            self.open()
        assert self._capture is not None
        ok, frame = self._capture.read()
        return ok, (frame if ok else None)

    def read_frame_at(self, frame_index: int) -> np.ndarray | None:
        if self._capture is None:
            self.open()
        assert self._capture is not None
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> VideoReader:
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class VideoWriterSink:
    """Atomik dosya yazımı ve H264/MP4V fallback destekli MP4 yazıcı."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self._output_path = output_path
        self._fps = max(1.0, float(fps))
        self._orig_size = (int(width), int(height))
        self._even_size = (width + width % 2, height + height % 2)
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._temp_file: Path | None = None
        self._writer: cv2.VideoWriter | None = None
        self._committed = False

    def open(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory(prefix="cattle-video-out-")
        self._temp_file = Path(self._temp_dir.name) / "rendered.mp4"
        writer = None
        if os.name == "nt":
            candidate = cv2.VideoWriter(
                str(self._temp_file),
                cv2.CAP_MSMF,
                cv2.VideoWriter_fourcc(*"H264"),
                self._fps,
                self._even_size,
            )
            if candidate.isOpened():
                writer = candidate
            else:
                candidate.release()

        if writer is None:
            writer = cv2.VideoWriter(
                str(self._temp_file),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                self._even_size,
            )
        if not writer.isOpened():
            writer.release()
            self.abort()
            raise MediaIOError(f"MP4 çıktı yazıcısı açılamadı: {self._output_path.name}")
        self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            self.open()
        assert self._writer is not None
        h, w = frame.shape[:2]
        ew, eh = self._even_size
        if w != ew or h != eh:
            frame = cv2.copyMakeBorder(frame, 0, max(0, eh - h), 0, max(0, ew - w), cv2.BORDER_REPLICATE)
        self._writer.write(frame)

    def commit(self) -> Path:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._temp_file is None or not self._temp_file.is_file():
            raise MediaIOError("Video çıktısı oluşturulamadı.")
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self._output_path.parent, suffix=".mp4", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            shutil.copyfile(self._temp_file, staged)
            staged.replace(self._output_path)
            self._committed = True
        finally:
            staged.unlink(missing_ok=True)
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None
        return self._output_path

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


class CameraStream:
    """Webcam indeksi veya RTSP IP kamera akışı için okuyucu."""

    def __init__(self, source: int | str) -> None:
        self._source = source
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> tuple[int, int, float]:
        if isinstance(self._source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self._source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self._source)
        else:
            cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            cap.release()
            raise MediaIOError(f"Kamera kaynağı açılamadı: {self._source}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 15.0
        self._capture = cap
        return w, h, fps

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            return False, None
        ok, frame = self._capture.read()
        return ok, (frame if ok else None)

    def reconnect(self) -> tuple[int, int, float]:
        """Kopan RTSP / kamera akışına yeniden bağlanır ve (genişlik, yükseklik, fps) döner."""
        self.close()
        return self.open()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class LatestFrameStream:
    """Arka plan okuma iş parçacığıyla yalnızca en güncel canlı kareyi tutan sıfır-gecikmeli RTSP/Webcam sarmalayıcı."""

    def __init__(self, source: int | str) -> None:
        self._stream = CameraStream(source)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._consecutive_failures: int = 0
        self._meta: tuple[int, int, float] = (640, 480, 15.0)

    def open(self) -> tuple[int, int, float]:
        self._meta = self._stream.open()
        self._start_reader()
        return self._meta

    def reconnect(self) -> tuple[int, int, float]:
        self._stop_reader()
        self._meta = self._stream.reconnect()
        with self._lock:
            self._latest_frame = None
            self._consecutive_failures = 0
        self._start_reader()
        return self._meta

    def _start_reader(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._grab_loop, name="cattle-live-grabber", daemon=True)
        self._thread.start()

    def _stop_reader(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._stream.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._latest_seq += 1
                    self._consecutive_failures = 0
            else:
                with self._lock:
                    self._consecutive_failures += 1
                time.sleep(0.02)

    def read_latest(self, last_seq: int) -> tuple[bool, np.ndarray | None, int, int]:
        """En son kareyi kopyalamadan döndürür: (yeni_kare_var, kare, sıra_no, ardışık_hata)."""
        with self._lock:
            if self._latest_frame is not None and self._latest_seq != last_seq:
                return True, self._latest_frame, self._latest_seq, self._consecutive_failures
            return False, None, last_seq, self._consecutive_failures

    def close(self) -> None:
        self._stop_reader()
        self._stream.close()
