"""Canlı Kamera (Sıfır-gecikmeli Webcam / RTSP IP Ahır Kamerası / Ahır Video Simülasyonu) izleme ekranı."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.models import CowObservation, FrameAnalysis
from cattle_vision.ui.widgets.crop_inspector import CropInspector
from cattle_vision.ui.widgets.media_canvas import MediaCanvas
from cattle_vision.ui.widgets.summary_cards import SummaryCards
from cattle_vision.ui.widgets.timeline_chart import TimelineChart
from cattle_vision.ui.workers import LiveCameraWorker


class LiveView(QWidget):
    """Gerçek zamanlı ahır kamerası, RTSP (otomatik yeniden bağlanmalı) veya simülasyon akışı ile canlı duruş takibi."""

    toast_requested = Signal(str, str)
    feedback_saved = Signal(int)

    def __init__(self, service: MediaAnalysisService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._service = service
        self._worker: LiveCameraWorker | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._last_annotated: np.ndarray | None = None
        self._last_analysis: FrameAnalysis | None = None
        self._selected_track_id: int | None = None
        self._history: deque[FrameAnalysis] = deque(maxlen=80)
        self._build_ui()

    def _default_sim_video(self) -> str:
        root = self._service.project_root
        for rel in (
            "test_medya/03_videolar_gercek/ahir_coklu_kamera_02.mp4",
            "test_medya/03_videolar_gercek/ahir_coklu_kamera_11.mp4",
            "evaluation/clips/V001.mp4",
        ):
            p = root / rel
            if p.is_file():
                return str(p)
        return ""

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Canlı Kamera İzleme")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Sıfır gecikmeli Webcam, otomatik yeniden bağlanmalı RTSP IP ahır kamerası veya simülasyon akışı. "
            "Herhangi bir ineğe tıklayarak yakın plan denetçiyi açabilirsiniz."
        )
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        root.addLayout(title_box)

        controls_card = QFrame()
        controls_card.setObjectName("Card")
        bar = QHBoxLayout(controls_card)
        bar.setContentsMargins(12, 10, 12, 10)
        bar.setSpacing(8)

        self._source_type = QComboBox()
        self._source_type.addItems(
            ["Simülasyon: Ahır Videosu", "Webcam 0", "Webcam 1", "RTSP / Video URL"]
        )
        self._source_type.currentIndexChanged.connect(self._on_source_type_changed)

        self._url_input = QLineEdit()
        self._url_input.setText(self._default_sim_video())
        self._url_input.setPlaceholderText("Simülasyon için video dosyası seçin veya rtsp://... girin")

        self._browse_btn = QPushButton("Seç…")
        self._browse_btn.clicked.connect(self._pick_sim_video)

        self._start_btn = QPushButton("Akışı Başlat")
        self._start_btn.setObjectName("PrimaryButton")
        self._start_btn.clicked.connect(self._start_stream)

        self._stop_btn = QPushButton("Durdur")
        self._stop_btn.setObjectName("DangerButton")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_stream)

        self._snapshot_btn = QPushButton("Kare Kaydet")
        self._snapshot_btn.setEnabled(False)
        self._snapshot_btn.clicked.connect(self._save_snapshot)

        bar.addWidget(self._source_type)
        bar.addWidget(self._url_input, stretch=1)
        bar.addWidget(self._browse_btn)
        bar.addWidget(self._start_btn)
        bar.addWidget(self._stop_btn)
        bar.addWidget(self._snapshot_btn)
        root.addWidget(controls_card)

        body = QHBoxLayout()
        body.setSpacing(12)

        left = QFrame()
        left.setObjectName("Card")
        c_layout = QVBoxLayout(left)
        c_layout.setContentsMargins(10, 10, 10, 10)
        c_layout.setSpacing(8)

        self._canvas = MediaCanvas()
        self._canvas.setAcceptDrops(False)
        self._canvas.observation_clicked.connect(self._on_track_clicked)
        self._canvas.observation_correction_requested.connect(self._on_feedback_correction)
        self._canvas.set_placeholder(
            "Canlı izlemeyi başlatmak için kamera kaynağı veya Ahır Videosu Simülasyonu seçip Akışı Başlat'a tıklayın"
        )
        c_layout.addWidget(self._canvas, stretch=1)

        self._live_chart = TimelineChart()
        c_layout.addWidget(self._live_chart)
        body.addWidget(left, stretch=3)

        side = QFrame()
        side.setObjectName("InspectorCard")
        side.setFixedWidth(345)
        s_layout = QVBoxLayout(side)
        s_layout.setContentsMargins(14, 14, 14, 14)
        s_layout.setSpacing(10)

        lbl = QLabel("Canlı Sürü Durumu")
        lbl.setObjectName("SectionTitle")
        s_layout.addWidget(lbl)

        self._summary = SummaryCards()
        s_layout.addWidget(self._summary)

        self._crop_inspector = CropInspector()
        self._crop_inspector.correction_requested.connect(self._on_feedback_correction)
        s_layout.addWidget(self._crop_inspector)

        self._herd_badge = QLabel("Akış bekleniyor")
        self._herd_badge.setWordWrap(True)
        self._herd_badge.setStyleSheet(
            "background-color: #111C2F; border: 1px solid #26354D; border-radius: 8px; padding: 10px; color: #CBD5E1;"
        )
        s_layout.addWidget(self._herd_badge)

        self._fps_label = QLabel("Durum: Hazır")
        self._fps_label.setObjectName("MutedLabel")
        self._fps_label.setWordWrap(True)
        s_layout.addWidget(self._fps_label)
        s_layout.addStretch(1)

        body.addWidget(side, stretch=1)
        root.addLayout(body, stretch=1)

        self._on_source_type_changed(0)

    def _on_source_type_changed(self, index: int) -> None:
        is_sim = index == 0
        is_rtsp = index == 3
        self._url_input.setEnabled(is_sim or is_rtsp)
        self._browse_btn.setVisible(is_sim)
        if is_rtsp and Path(self._url_input.text()).is_file():
            self._url_input.clear()
            self._url_input.setPlaceholderText("rtsp://kullanici:sifre@192.168.1.50:554/stream1")
        elif is_sim and not self._url_input.text().strip():
            self._url_input.setText(self._default_sim_video())

    def _pick_sim_video(self) -> None:
        dst, _ = QFileDialog.getOpenFileName(
            self, "Simülasyon Videosu Seç", "", "Video Dosyaları (*.mp4 *.webm *.mov *.avi *.mkv)"
        )
        if dst:
            self._url_input.setText(dst)

    def _start_stream(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        idx = self._source_type.currentIndex()
        loop_video = False
        if idx == 0:
            p = Path(self._url_input.text().strip())
            if not p.is_file():
                QMessageBox.information(self, "Video Seçin", "Lütfen geçerli bir simülasyon video dosyası seçin.")
                return
            source: int | str | Path = p
            loop_video = True
        elif idx in (1, 2):
            source = idx - 1
        else:
            url = self._url_input.text().strip()
            if not url:
                QMessageBox.information(self, "Kaynak Gerekli", "Lütfen geçerli bir RTSP veya akış adresi girin.")
                return
            source = url

        self._history.clear()
        self._selected_track_id = None
        self._crop_inspector.show_observation(None, None)
        self._live_chart.set_frames([])
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._fps_label.setText("Durum: Akış başlatılıyor…")

        worker = LiveCameraWorker(self._service, source, loop_video=loop_video)
        worker.frame_ready.connect(self._on_frame_ready)
        worker.status_changed.connect(self._on_status)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start()

    def _stop_stream(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.request_stop()
            self._stop_btn.setEnabled(False)

    def _on_frame_ready(
        self,
        raw_frame: np.ndarray,
        annotated: np.ndarray,
        analysis: FrameAnalysis,
        fps: float,
    ) -> None:
        self._last_raw_frame = raw_frame
        self._last_analysis = analysis
        if self._selected_track_id is not None:
            display = self._service.render_frame(
                raw_frame, analysis, selected_track_id=self._selected_track_id
            )
            self._last_annotated = display
            match = next((o for o in analysis.observations if o.track_id == self._selected_track_id), None)
            if match is not None:
                self._crop_inspector.show_observation(match, self._service.crop_observation(raw_frame, match, 0.12))
            else:
                self._crop_inspector.show_observation(None, None)
        else:
            self._last_annotated = annotated

        self._history.append(analysis)
        self._canvas.set_frame(self._last_annotated, analysis)
        self._summary.update_from_frame(analysis)
        self._live_chart.set_frames(list(self._history))
        self._live_chart.set_active_index(len(self._history) - 1)
        self._snapshot_btn.setEnabled(True)
        prof = "Hızlı" if self._service.config.model_profile == "fast" else "Hassas"
        self._fps_label.setText(f"Canlı ({prof}) · {fps:.1f} FPS · Çıkarım: {analysis.inference_ms:.0f} ms")

        if analysis.cow_count == 0:
            self._herd_badge.setText("Kadrajda sığır tespit edilmedi.")
        else:
            ly_pct = round(analysis.lying_count / analysis.cow_count * 100)
            st_pct = round(analysis.standing_count / analysis.cow_count * 100)
            self._herd_badge.setText(
                f"Sürü Özeti: {analysis.cow_count} sığır izleniyor\n"
                f"Dinlenme (Yatıyor): %{ly_pct}  ·  Aktif (Ayakta): %{st_pct}"
            )

    def _on_track_clicked(self, track_id: int | None) -> None:
        self._selected_track_id = track_id
        if track_id is None or self._last_raw_frame is None or self._last_analysis is None:
            self._crop_inspector.show_observation(None, None)
            return
        match = next((o for o in self._last_analysis.observations if o.track_id == track_id), None)
        if match is not None:
            self._crop_inspector.show_observation(
                match, self._service.crop_observation(self._last_raw_frame, match, 0.12)
            )
            rendered = self._service.render_frame(
                self._last_raw_frame, self._last_analysis, selected_track_id=track_id
            )
            self._canvas.set_frame(rendered, self._last_analysis)

    def _on_feedback_correction(self, obs: CowObservation, corrected_label: str) -> None:
        if self._last_raw_frame is None:
            return
        try:
            self._service.save_feedback_correction(self._last_raw_frame, obs, corrected_label, "live_camera")
            total = self._service.feedback_count()
            self.toast_requested.emit(f"Canlı geri bildirim kaydedildi (Toplam {total})", "success")
            self.feedback_saved.emit(total)
        except Exception as exc:
            self.toast_requested.emit(f"Geri bildirim kaydedilemedi: {exc}", "error")

    def _on_status(self, text: str) -> None:
        self._fps_label.setText(f"Durum: {text}")

    def _on_failed(self, error: str) -> None:
        self._fps_label.setText(f"Hata: {error}")
        QMessageBox.warning(self, "Kamera / Akış Hatası", error)

    def _on_finished(self) -> None:
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._worker = None

    def _save_snapshot(self) -> None:
        if self._last_annotated is None:
            return
        dst, _ = QFileDialog.getSaveFileName(self, "Anlık Kareyi Kaydet", "canli_kare.png", "PNG Görsel (*.png)")
        if dst:
            self._service.save_image(self._last_annotated, Path(dst))
            msg = f"Kare kaydedildi: {Path(dst).name}"
            self._fps_label.setText(msg)
            self.toast_requested.emit(msg, "success")

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(3000)
