"""Analiz Stüdyosu — Klasör gezintisi, İzleme Alanı, 0-ms eşik güncelleme, kırpım denetçisi, filtre ve geri bildirim."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.events import AnalysisProgress
from cattle_vision.domain.models import (
    BoundingBox,
    CowObservation,
    FrameAnalysis,
    MediaAnalysisReport,
    MediaKind,
    PostureLabel,
)
from cattle_vision.ui.widgets.crop_inspector import CropInspector
from cattle_vision.ui.widgets.detection_table import ObservationTable, TrackSummaryTable
from cattle_vision.ui.widgets.media_canvas import MediaCanvas
from cattle_vision.ui.widgets.summary_cards import SummaryCards
from cattle_vision.ui.widgets.timeline_chart import TimelineChart
from cattle_vision.ui.widgets.video_controls import VideoControls
from cattle_vision.ui.workers import ImageAnalysisWorker, VideoAnalysisWorker, VideoExportWorker

_FEEDBACK_LABELS = {
    "lying": "Yatıyor",
    "standing": "Ayakta",
    "not_cow": "Sığır Değil",
}


class StudioView(QWidget):
    """Otomatik tespit + klasör gezintisi + İzleme Alanı + kırpım denetçisi + 0-ms eşik yenileme."""

    config_changed_externally = Signal(object)  # PipelineConfig
    toast_requested = Signal(str, str)  # message, level
    feedback_saved = Signal(int)  # total feedback count

    def __init__(self, service: MediaAnalysisService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._service = service
        self._source_path: Path | None = None
        self._sibling_files: list[Path] = []
        self._sibling_index: int = -1
        self._report: MediaAnalysisReport | None = None
        self._raw_image: np.ndarray | None = None
        self._annotated_image: np.ndarray | None = None
        self._current_raw_frame: np.ndarray | None = None
        self._current_display_analysis: FrameAnalysis | None = None
        self._preview_jpegs: list[bytes] = []
        self._video_reader: Any = None
        self._active_step = 0
        self._selected_track_id: int | None = None
        self._active_filter: PostureLabel | None = None
        self._show_original = False
        self._watch_zone_source: BoundingBox | None = None  # Kaynak (orijinal) piksel koordinatlarında
        self._worker: ImageAnalysisWorker | VideoAnalysisWorker | VideoExportWorker | None = None
        self._playback_speed = 1.0

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_playback)

        self._build_ui()
        self._bind_shortcuts()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(10)

        # Üst başlık + klasör içi Önceki/Sonraki gezinti
        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Analiz Stüdyosu")
        title.setObjectName("PageTitle")
        self._file_subtitle = QLabel(
            "Fotoğraf veya video açtığınızda tüm sığırlar otomatik tespit edilir · Kısayollar: Boşluk (Oynat), B (Orijinal), PgUp/PgDn (Dosya)"
        )
        self._file_subtitle.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(self._file_subtitle)
        top_row.addLayout(title_box, stretch=1)

        # Klasör içi dosya gezinti şeridi
        self._prev_file_btn = QPushButton("◀ Önceki")
        self._prev_file_btn.setObjectName("IconButton")
        self._prev_file_btn.setToolTip("Aynı klasördeki önceki medya dosyası (Kısayol: PageUp)")
        self._prev_file_btn.setVisible(False)
        self._prev_file_btn.clicked.connect(lambda: self._navigate_sibling(-1))

        self._file_pos_lbl = QLabel("")
        self._file_pos_lbl.setObjectName("MutedLabel")
        self._file_pos_lbl.setVisible(False)

        self._next_file_btn = QPushButton("Sonraki ▶")
        self._next_file_btn.setObjectName("IconButton")
        self._next_file_btn.setToolTip("Aynı klasördeki sonraki medya dosyası (Kısayol: PageDown)")
        self._next_file_btn.setVisible(False)
        self._next_file_btn.clicked.connect(lambda: self._navigate_sibling(1))

        top_row.addWidget(self._prev_file_btn)
        top_row.addWidget(self._file_pos_lbl)
        top_row.addWidget(self._next_file_btn)
        root.addLayout(top_row)

        # Ana araç çubuğu
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self._open_btn = QPushButton("Dosya Aç")
        self._open_btn.setObjectName("PrimaryButton")
        self._open_btn.clicked.connect(self.pick_file)

        self._samples_btn = QPushButton("Örnekler / Son ▾")
        self._samples_btn.setToolTip("Son açılan dosyalar ile hazır ahır, mera, HD video ve negatif test örnekleri")
        self._samples_menu = QMenu(self)
        self._samples_btn.setMenu(self._samples_menu)
        self._samples_menu.aboutToShow.connect(self._populate_samples_menu)

        self._rerun_btn = QPushButton("Yeniden Analiz")
        self._rerun_btn.setEnabled(False)
        self._rerun_btn.clicked.connect(self.run_analysis)

        self._compare_btn = QPushButton("Orijinal (B)")
        self._compare_btn.setObjectName("ToggleButton")
        self._compare_btn.setCheckable(True)
        self._compare_btn.setEnabled(False)
        self._compare_btn.setToolTip("Ham görüntüyü işaretli analizle karşılaştır (Kısayol: B)")
        self._compare_btn.toggled.connect(self._on_original_toggled)

        self._zone_btn = QPushButton("İzleme Alanı")
        self._zone_btn.setObjectName("ToggleButton")
        self._zone_btn.setCheckable(True)
        self._zone_btn.setToolTip("Otomatik tespiti yalnızca çizdiğiniz ahır/mera bölgesi içinde çalıştır")
        self._zone_btn.toggled.connect(self._on_zone_mode_toggled)

        self._clear_zone_btn = QPushButton("Alanı Temizle")
        self._clear_zone_btn.setVisible(False)
        self._clear_zone_btn.clicked.connect(self._clear_watch_zone)

        self._roi_btn = QPushButton("Manuel Bölge")
        self._roi_btn.setObjectName("ToggleButton")
        self._roi_btn.setCheckable(True)
        self._roi_btn.setToolTip("İsteğe bağlı: Yalnızca çizdiğiniz tek dikdörtgen içini sınıflandır")
        self._roi_btn.toggled.connect(self._on_manual_mode_toggled)

        self._clear_roi_btn = QPushButton("Bölgeyi Temizle")
        self._clear_roi_btn.setVisible(False)
        self._clear_roi_btn.clicked.connect(self._clear_manual_roi)

        self._export_media_btn = QPushButton("Çıktıyı Kaydet")
        self._export_media_btn.setEnabled(False)
        self._export_media_btn.clicked.connect(self.export_media)

        self._export_report_btn = QPushButton("Rapor (JSON/CSV)")
        self._export_report_btn.setEnabled(False)
        self._export_report_btn.clicked.connect(self.export_report)

        toolbar.addWidget(self._open_btn)
        toolbar.addWidget(self._samples_btn)
        toolbar.addWidget(self._rerun_btn)
        toolbar.addWidget(self._compare_btn)
        toolbar.addWidget(self._zone_btn)
        toolbar.addWidget(self._clear_zone_btn)
        toolbar.addWidget(self._roi_btn)
        toolbar.addWidget(self._clear_roi_btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self._export_media_btn)
        toolbar.addWidget(self._export_report_btn)
        root.addLayout(toolbar)

        # Ana bölünmüş çalışma alanı
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        left_panel = QFrame()
        left_panel.setObjectName("Card")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 12, 12, 10)
        left_layout.setSpacing(8)

        self._canvas = MediaCanvas()
        self._canvas.file_dropped.connect(self.open_file)
        self._canvas.observation_clicked.connect(self._on_canvas_track_clicked)
        self._canvas.observation_correction_requested.connect(self._on_feedback_correction)
        self._canvas.manual_roi_changed.connect(self._on_manual_roi_drawn)
        self._canvas.watch_zone_changed.connect(self._on_watch_zone_drawn)
        self._canvas.zoom_changed.connect(self._on_zoom_changed)
        left_layout.addWidget(self._canvas, stretch=1)

        self._video_controls = VideoControls()
        self._video_controls.setVisible(False)
        self._video_controls.play_toggled.connect(self._on_play_toggled)
        self._video_controls.frame_selected.connect(self._show_video_step)
        self._video_controls.step_requested.connect(self._step_video)
        self._video_controls.speed_changed.connect(self._on_speed_changed)
        left_layout.addWidget(self._video_controls)

        self._timeline = TimelineChart()
        self._timeline.setVisible(False)
        self._timeline.index_clicked.connect(self._show_video_step)
        left_layout.addWidget(self._timeline)

        # Alt durum, ilerleme ve yakınlaştırma çubuğu
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self._status_label = QLabel("Hazır · Başlamak için bir fotoğraf veya video bırakın.")
        self._status_label.setObjectName("MutedLabel")

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedWidth(160)
        self._progress_bar.setVisible(False)

        self._cancel_btn = QPushButton("İptal")
        self._cancel_btn.setObjectName("DangerButton")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._cancel_analysis)

        self._zoom_out_btn = QPushButton("−")
        self._zoom_out_btn.setObjectName("IconButton")
        self._zoom_out_btn.setFixedWidth(32)
        self._zoom_out_btn.setToolTip("Uzaklaştır")
        self._zoom_out_btn.clicked.connect(lambda: self._canvas.adjust_zoom(1.0 / 1.25))

        self._zoom_reset_btn = QPushButton("%100")
        self._zoom_reset_btn.setObjectName("IconButton")
        self._zoom_reset_btn.setFixedWidth(62)
        self._zoom_reset_btn.setToolTip("Ekrana sığdır (Kısayol: 0)")
        self._zoom_reset_btn.clicked.connect(self._canvas.reset_zoom)

        self._zoom_in_btn = QPushButton("+")
        self._zoom_in_btn.setObjectName("IconButton")
        self._zoom_in_btn.setFixedWidth(32)
        self._zoom_in_btn.setToolTip("Yakınlaştır")
        self._zoom_in_btn.clicked.connect(lambda: self._canvas.adjust_zoom(1.25))

        status_row.addWidget(self._status_label, stretch=1)
        status_row.addWidget(self._progress_bar)
        status_row.addWidget(self._cancel_btn)
        status_row.addWidget(self._zoom_out_btn)
        status_row.addWidget(self._zoom_reset_btn)
        status_row.addWidget(self._zoom_in_btn)
        left_layout.addLayout(status_row)

        # Sağ denetçi paneli
        right_panel = QFrame()
        right_panel.setObjectName("InspectorCard")
        right_panel.setMinimumWidth(370)
        right_panel.setMaximumWidth(460)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(14, 12, 14, 12)
        right_layout.setSpacing(9)

        inspector_title = QLabel("Analiz Özeti")
        inspector_title.setObjectName("SectionTitle")
        right_layout.addWidget(inspector_title)

        self._summary_cards = SummaryCards()
        right_layout.addWidget(self._summary_cards)

        # Hızlı eşik ayarı satırı (Güven değişince 0 ms'de anlık yenileme!)
        quick_box = QFrame()
        quick_box.setObjectName("KpiCard")
        q_layout = QHBoxLayout(quick_box)
        q_layout.setContentsMargins(10, 6, 10, 6)
        q_layout.setSpacing(8)

        lbl_det = QLabel("Tespit:")
        lbl_det.setObjectName("MutedLabel")
        self._quick_det = QDoubleSpinBox()
        self._quick_det.setRange(0.10, 0.90)
        self._quick_det.setSingleStep(0.05)
        self._quick_det.setDecimals(2)
        self._quick_det.setFixedWidth(74)
        self._quick_det.setValue(self._service.config.detection_confidence)
        self._quick_det.setToolTip("Sığır tespit güven eşiği (değişirse yeniden analiz eder)")

        lbl_rev = QLabel("Güven:")
        lbl_rev.setObjectName("MutedLabel")
        self._quick_rev = QDoubleSpinBox()
        self._quick_rev.setRange(0.50, 0.95)
        self._quick_rev.setSingleStep(0.05)
        self._quick_rev.setDecimals(2)
        self._quick_rev.setFixedWidth(74)
        self._quick_rev.setValue(self._service.config.review_threshold)
        self._quick_rev.setToolTip("Belirsiz eşiği (sadece bu değişirse modeli tekrar çalıştırmadan 0 ms'de uygular)")

        self._quick_apply = QPushButton("Uygula")
        self._quick_apply.setObjectName("IconButton")
        self._quick_apply.setFixedWidth(68)
        self._quick_apply.clicked.connect(self._apply_quick_thresholds)

        q_layout.addWidget(lbl_det)
        q_layout.addWidget(self._quick_det)
        q_layout.addWidget(lbl_rev)
        q_layout.addWidget(self._quick_rev)
        q_layout.addStretch(1)
        q_layout.addWidget(self._quick_apply)
        right_layout.addWidget(quick_box)

        # Duruş filtre çubuğu
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        self._filter_buttons: dict[PostureLabel | None, QPushButton] = {}
        for label_val, title_txt in (
            (None, "Tümü"),
            (PostureLabel.STANDING, "Ayakta"),
            (PostureLabel.LYING, "Yatıyor"),
            (PostureLabel.UNCERTAIN, "Belirsiz"),
        ):
            pill = QPushButton(title_txt)
            pill.setObjectName("FilterPill")
            pill.setCheckable(True)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            if label_val is None:
                pill.setChecked(True)
            pill.clicked.connect(lambda _c=False, lv=label_val: self._set_posture_filter(lv))
            self._filter_group.addButton(pill)
            self._filter_buttons[label_val] = pill
            filter_row.addWidget(pill)
        filter_row.addStretch(1)
        right_layout.addLayout(filter_row)

        # Seçili İnek Kırpım Denetçisi
        self._crop_inspector = CropInspector()
        self._crop_inspector.correction_requested.connect(self._on_feedback_correction)
        right_layout.addWidget(self._crop_inspector)

        self._tabs = QTabWidget()
        self._obs_table = ObservationTable()
        self._obs_table.track_selected.connect(self._on_table_track_selected)
        self._track_table = TrackSummaryTable()
        self._track_table.track_selected.connect(self._on_summary_track_selected)
        self._tabs.addTab(self._obs_table, "Anlık Sığırlar")
        self._tabs.addTab(self._track_table, "Takip Özeti")
        right_layout.addWidget(self._tabs, stretch=1)

        self._meta_label = QLabel()
        self._meta_label.setObjectName("MutedLabel")
        self._meta_label.setWordWrap(True)
        self.refresh_model_info()
        right_layout.addWidget(self._meta_label)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.pick_file)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._toggle_play_shortcut)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_video(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_video(1))
        QShortcut(QKeySequence(Qt.Key.Key_PageUp), self, activated=lambda: self._navigate_sibling(-1))
        QShortcut(QKeySequence(Qt.Key.Key_PageDown), self, activated=lambda: self._navigate_sibling(1))
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._handle_escape)
        QShortcut(QKeySequence("0"), self, activated=self._canvas.reset_zoom)
        QShortcut(QKeySequence("B"), self, activated=self._toggle_original_shortcut)

    def refresh_model_info(self) -> None:
        self._meta_label.setText(
            f"Dedektör: {self._service.pipeline.detector_name}\n"
            f"Sınıflandırıcı: {self._service.pipeline.classifier_name}"
        )

    def sync_config_controls(self, config: PipelineConfig) -> None:
        self._quick_det.blockSignals(True)
        self._quick_rev.blockSignals(True)
        self._quick_det.setValue(config.detection_confidence)
        self._quick_rev.setValue(config.review_threshold)
        self._quick_det.blockSignals(False)
        self._quick_rev.blockSignals(False)

    def _refresh_sibling_nav(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            self._sibling_files = []
            self._sibling_index = -1
        else:
            self._sibling_files = self._service.list_sibling_media(path)
            resolved = path.resolve()
            self._sibling_index = next(
                (i for i, p in enumerate(self._sibling_files) if p.resolve() == resolved),
                -1,
            )
        has_nav = len(self._sibling_files) > 1 and self._sibling_index >= 0
        self._prev_file_btn.setVisible(has_nav)
        self._file_pos_lbl.setVisible(has_nav)
        self._next_file_btn.setVisible(has_nav)
        if has_nav:
            self._file_pos_lbl.setText(f"{self._sibling_index + 1} / {len(self._sibling_files)}")
            self._prev_file_btn.setEnabled(self._sibling_index > 0 and not self._is_busy())
            self._next_file_btn.setEnabled(
                self._sibling_index < len(self._sibling_files) - 1 and not self._is_busy()
            )

    def _navigate_sibling(self, delta: int) -> None:
        if self._is_busy() or not self._sibling_files or self._sibling_index < 0:
            return
        target_idx = self._sibling_index + delta
        if 0 <= target_idx < len(self._sibling_files):
            self.open_file(self._sibling_files[target_idx])

    def _apply_quick_thresholds(self) -> None:
        old_det = round(self._service.config.detection_confidence, 2)
        new_det = round(self._quick_det.value(), 2)
        new_rev = round(self._quick_rev.value(), 2)
        updated = replace(
            self._service.config,
            detection_confidence=new_det,
            review_threshold=new_rev,
        )
        self._service.update_config(updated)
        self.config_changed_externally.emit(updated)

        if self._report is not None and not self._is_busy() and abs(new_det - old_det) < 1e-4:
            # Yalnızca Güven (review_threshold) değişti -> modeli tekrar çalıştırmadan 0 ms'de yeniden etiketle!
            self._report = self._service.reapply_review_threshold(self._report, new_rev)
            self._track_table.set_summaries(self._report.track_summaries)
            if self._report.media_kind == MediaKind.VIDEO and self._report.frames:
                self._timeline.set_frames(self._report.frames)
                self._timeline.set_active_index(self._active_step)
            elif self._report.frames:
                self._summary_cards.update_from_frame(self._report.frames[0])
            self._rerender_current()
            self._status_label.setText(f"Güven eşiği (%{round(new_rev * 100)}) anında uygulandı.")
            self.toast_requested.emit("Güven eşiği yeniden analiz gerekmeden anında uygulandı.", "info")
            return

        if self._source_path is not None and not self._is_busy():
            self.run_analysis()
        else:
            self._status_label.setText("Eşikler güncellendi.")
            self.toast_requested.emit("Tespit ve güven eşikleri güncellendi.", "info")

    def _record_recent_file(self, path: Path) -> None:
        resolved = str(path.resolve())
        current = [p for p in self._service.config.recent_files if p != resolved]
        updated_list = [resolved] + current[:9]
        if updated_list == self._service.config.recent_files:
            return
        updated = replace(self._service.config, recent_files=updated_list)
        self._service.update_config(updated)
        self.config_changed_externally.emit(updated)

    def _clear_recent_files(self) -> None:
        updated = replace(self._service.config, recent_files=[])
        self._service.update_config(updated)
        self.config_changed_externally.emit(updated)
        self.toast_requested.emit("Son açılan dosyalar geçmişi temizlendi.", "info")

    def _populate_samples_menu(self) -> None:
        self._samples_menu.clear()

        existing_recents = [Path(p) for p in self._service.config.recent_files if Path(p).is_file()]
        if existing_recents:
            recent_menu = self._samples_menu.addMenu("Son Açılanlar")
            for rp in existing_recents[:10]:
                act = recent_menu.addAction(rp.name)
                act.setToolTip(str(rp))
                act.triggered.connect(lambda _c=False, p=rp: self.open_file(p))
            recent_menu.addSeparator()
            clear_act = recent_menu.addAction("Geçmişi Temizle")
            clear_act.triggered.connect(self._clear_recent_files)
            self._samples_menu.addSeparator()

        root = self._service.project_root
        sections = [
            ("Çoklu İnekli Ahır Videoları / HD", root / "test_medya" / "03_videolar_gercek", 8),
            ("Çoklu İnekli Ahır Fotoğrafları", root / "test_medya" / "02_ahir_coklu_inek", 6),
            ("Yeni Açık Alan / Mera Fotoğrafları", root / "test_medya" / "01_fotograflar_yeni", 6),
            ("Negatif Test (İneksiz / At / Koyun)", root / "test_medya" / "04_negatif_test_ineksiz", 6),
            ("Bağımsız Değerlendirme Fotoğrafları", root / "evaluation" / "photos", 5),
        ]
        any_added = False
        for title, folder, limit in sections:
            if not folder.is_dir():
                continue
            files = sorted(
                p for p in folder.iterdir() if p.is_file() and self._service.is_supported_media(p)
            )[:limit]
            if not files:
                continue
            sub = self._samples_menu.addMenu(title)
            for fp in files:
                action = sub.addAction(fp.name)
                action.triggered.connect(lambda _checked=False, p=fp: self.open_file(p))
            any_added = True

        if not any_added and not existing_recents:
            empty = self._samples_menu.addAction("Örnek medya klasörü bulunamadı")
            empty.setEnabled(False)

    def pick_file(self) -> None:
        if self._is_busy():
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Fotoğraf veya Video Seç",
            "",
            "Medya Dosyaları (*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.mov *.avi *.mkv *.webm);;Tüm Dosyalar (*.*)",
        )
        if file_path:
            self.open_file(Path(file_path))

    def _reset_media_state(self, path: Path) -> None:
        self._stop_playback()
        self._close_video_reader()
        self._source_path = path
        self._report = None
        self._raw_image = None
        self._annotated_image = None
        self._current_raw_frame = None
        self._current_display_analysis = None
        self._preview_jpegs.clear()
        self._selected_track_id = None
        self._watch_zone_source = None
        self._crop_inspector.show_observation(None, None)
        self._compare_btn.setChecked(False)
        self._compare_btn.setEnabled(False)
        self._canvas.set_overlay_badge("")
        self._canvas.set_manual_roi(None)
        self._canvas.set_watch_zone(None)
        self._canvas.reset_zoom()
        self._clear_roi_btn.setVisible(False)
        self._clear_zone_btn.setVisible(False)
        self._file_subtitle.setText(f"{path.name}")
        self._rerun_btn.setEnabled(True)
        self._export_media_btn.setEnabled(False)
        self._export_report_btn.setEnabled(False)
        self._refresh_sibling_nav(path)
        if path.is_file():
            self._record_recent_file(path)

    def open_file(self, path: Path) -> None:
        if self._is_busy():
            return
        self._reset_media_state(path)
        self.run_analysis()

    def open_cached_report(self, path: Path, report: MediaAnalysisReport | None) -> None:
        """Toplu Analiz'den gelen hazır raporu yeniden model çalıştırmadan anında Stüdyo'da açar."""
        if self._is_busy():
            return
        if report is None or not report.frames:
            self.open_file(path)
            return

        self._reset_media_state(path)
        if report.media_kind == MediaKind.IMAGE:
            try:
                raw = self._service.load_image(path)
                annotated = self._service.render_frame(raw, report.frames[0])
                self._on_image_finished(report, raw, annotated)
                self.toast_requested.emit("Toplu analiz sonucu önbellekten anında açıldı.", "info")
                return
            except Exception:
                self.run_analysis()
                return
        elif report.media_kind == MediaKind.VIDEO:
            # Videoda hazır raporu doğrudan yükle + VideoReader ile anlık kare gösterimi yap
            self._on_video_finished(report, [b"" for _ in report.frames])
            self.toast_requested.emit("Toplu analiz video raporu önbellekten açıldı.", "info")
            return

    def run_analysis(self) -> None:
        if self._source_path is None or self._is_busy():
            return
        self._stop_playback()
        self._close_video_reader()
        self._selected_track_id = None
        self._crop_inspector.show_observation(None, None)
        self._preview_jpegs.clear()
        manual_rois: list[BoundingBox] | None = (
            [self._canvas.manual_roi] if self._canvas.manual_roi is not None else None
        )
        watch_zone = self._watch_zone_source if manual_rois is None else None

        self._set_busy(True)
        if self._service.is_video_file(self._source_path):
            self._status_label.setText(f"Video analiz ediliyor: {self._source_path.name}…")
            self._progress_bar.setVisible(True)
            self._progress_bar.setValue(0)
            self._cancel_btn.setVisible(True)

            worker = VideoAnalysisWorker(
                self._service,
                self._source_path,
                manual_rois=manual_rois,
                watch_zone=watch_zone,
            )
            worker.progress.connect(self._on_video_progress)
            worker.finished_ok.connect(self._on_video_finished)
            worker.cancelled.connect(self._on_analysis_cancelled)
            worker.failed.connect(self._on_analysis_failed)
            self._worker = worker
            worker.start()
        else:
            self._video_controls.setVisible(False)
            self._timeline.setVisible(False)
            self._status_label.setText(f"Fotoğraf analiz ediliyor: {self._source_path.name}…")

            worker = ImageAnalysisWorker(
                self._service,
                self._source_path,
                manual_rois=manual_rois,
                watch_zone=watch_zone,
            )
            worker.finished_ok.connect(self._on_image_finished)
            worker.failed.connect(self._on_analysis_failed)
            self._worker = worker
            worker.start()

    def _filtered_observations(self, observations: list[CowObservation]) -> list[CowObservation]:
        if self._active_filter is None:
            return observations
        return [o for o in observations if o.posture.label == self._active_filter]

    def _set_posture_filter(self, label: PostureLabel | None) -> None:
        self._active_filter = label
        self._rerender_current()

    def _on_original_toggled(self, checked: bool) -> None:
        self._show_original = checked
        self._canvas.set_overlay_badge("Orijinal Görüntü (B)" if checked else "")
        self._rerender_current()

    def _toggle_original_shortcut(self) -> None:
        if self._compare_btn.isEnabled():
            self._compare_btn.toggle()

    def _on_image_finished(self, report: MediaAnalysisReport, raw: np.ndarray, annotated: np.ndarray) -> None:
        self._set_busy(False)
        self._report = report
        self._raw_image = raw
        self._annotated_image = annotated
        self._current_raw_frame = raw
        frame_analysis = report.frames[0]
        self._current_display_analysis = frame_analysis

        self._summary_cards.update_from_frame(frame_analysis)
        self._track_table.set_summaries(report.track_summaries)
        self._tabs.setCurrentIndex(0)
        self._compare_btn.setEnabled(True)
        self._export_media_btn.setEnabled(True)
        self._export_report_btn.setEnabled(True)

        self._render_image_state(reset_view=True)

        self._file_subtitle.setText(
            f"{Path(report.source_path).name}  ·  Fotoğraf  ·  {report.width}×{report.height}"
        )
        if frame_analysis.cow_count == 0:
            self._status_label.setText("Bu görselde sığır tespit edilmedi. Gerekirse Manuel Bölge kullanabilirsiniz.")
        else:
            self._status_label.setText(
                f"{frame_analysis.cow_count} sığır tespit edildi "
                f"(Ayakta: {frame_analysis.standing_count}, Yatıyor: {frame_analysis.lying_count}) "
                f"· {frame_analysis.inference_ms:.0f} ms"
            )

    def _render_image_state(self, *, reset_view: bool = False) -> None:
        if self._report is None or self._raw_image is None:
            return
        analysis = self._report.frames[0]
        self._current_raw_frame = self._raw_image
        self._current_display_analysis = analysis
        self._canvas.set_watch_zone(self._watch_zone_source)

        if self._show_original:
            display_frame = self._raw_image
        else:
            display_frame = self._service.render_frame(
                self._raw_image,
                analysis,
                selected_track_id=self._selected_track_id,
                filter_label=self._active_filter,
            )
            self._annotated_image = display_frame

        filtered = self._filtered_observations(analysis.observations)
        canvas_analysis = FrameAnalysis(
            frame_index=analysis.frame_index,
            timestamp_sec=analysis.timestamp_sec,
            width=analysis.width,
            height=analysis.height,
            observations=filtered,
            inference_ms=analysis.inference_ms,
        )
        self._canvas.set_frame(display_frame, canvas_analysis, reset_view=reset_view)
        self._obs_table.set_observations(filtered)
        self._obs_table.select_track(self._selected_track_id)
        self._update_crop_inspector(self._raw_image, analysis)

    def _on_video_progress(self, progress: AnalysisProgress) -> None:
        self._progress_bar.setValue(int(progress.percent))
        fps_text = f" · {progress.fps:.1f} kare/sn" if progress.fps > 0 else ""
        self._status_label.setText(f"{progress.message}{fps_text}")

    def _on_video_finished(self, report: MediaAnalysisReport, preview_jpegs: list[bytes]) -> None:
        self._set_busy(False)
        self._report = report
        self._preview_jpegs = preview_jpegs
        self._active_step = 0
        self._track_table.set_summaries(report.track_summaries)

        if report.frames:
            if any(not b for b in preview_jpegs):
                try:
                    self._video_reader = self._service.open_video_reader(Path(report.source_path))
                    self._video_reader.open()
                except Exception:
                    self._video_reader = None
            self._video_controls.configure(len(report.frames), report.duration_sec)
            self._video_controls.setVisible(True)
            self._timeline.set_frames(report.frames)
            self._timeline.setVisible(True)
            self._compare_btn.setEnabled(True)
            self._show_video_step(0, reset_view=True)

        self._export_media_btn.setEnabled(bool(report.frames))
        self._export_report_btn.setEnabled(True)
        self._file_subtitle.setText(
            f"{Path(report.source_path).name}  ·  Video  ·  {report.width}×{report.height}  ·  "
            f"{report.fps:.1f} FPS  ·  {report.duration_sec:.1f} sn"
        )
        self._status_label.setText(
            f"Tamamlandı: {report.analyzed_frames} kare analiz edildi · "
            f"En yüksek {report.peak_cow_count} sığır · "
            f"Ayakta %{report.standing_ratio * 100:.0f} / Yatıyor %{report.lying_ratio * 100:.0f}"
        )
        self._meta_label.setText(
            f"Takip edilen benzersiz sığır: {len(report.track_summaries)} · "
            f"Model v{report.model_version}"
        )

    def _on_analysis_cancelled(self) -> None:
        self._set_busy(False)
        self._status_label.setText("İşlem iptal edildi.")

    def _on_analysis_failed(self, message: str) -> None:
        self._set_busy(False)
        self._status_label.setText(f"Hata: {message}")
        QMessageBox.warning(self, "Analiz Hatası", message)

    def _decode_step_frame(self, step_idx: int, analysis: FrameAnalysis) -> np.ndarray | None:
        if 0 <= step_idx < len(self._preview_jpegs) and self._preview_jpegs[step_idx]:
            decoded = self._service.decode_preview(self._preview_jpegs[step_idx])
            if decoded is not None:
                return decoded
        if self._video_reader is not None:
            return self._video_reader.read_frame_at(analysis.frame_index)
        return None

    def _show_video_step(self, step_index: int, *, reset_view: bool = False) -> None:
        if self._report is None or not self._report.frames:
            return
        idx = max(0, min(step_index, len(self._report.frames) - 1))
        self._active_step = idx
        analysis = self._report.frames[idx]

        raw_frame = self._decode_step_frame(idx, analysis)
        if raw_frame is not None:
            ph, pw = raw_frame.shape[:2]
            scaled = analysis.scaled_to(pw, ph)
            self._current_raw_frame = raw_frame
            self._current_display_analysis = scaled
            self._canvas.set_watch_zone(
                self._watch_zone_source.scaled_to(self._report.width, self._report.height, pw, ph)
                if self._watch_zone_source is not None
                else None
            )

            if self._show_original:
                rendered = raw_frame
            else:
                rendered = self._service.render_frame(
                    raw_frame,
                    scaled,
                    selected_track_id=self._selected_track_id,
                    filter_label=self._active_filter,
                )

            filtered_scaled = FrameAnalysis(
                frame_index=scaled.frame_index,
                timestamp_sec=scaled.timestamp_sec,
                width=scaled.width,
                height=scaled.height,
                observations=self._filtered_observations(scaled.observations),
                inference_ms=scaled.inference_ms,
            )
            self._canvas.set_frame(rendered, filtered_scaled, reset_view=reset_view)
            self._update_crop_inspector(raw_frame, scaled)

        self._summary_cards.update_from_frame(analysis)
        self._obs_table.set_observations(self._filtered_observations(analysis.observations))
        self._obs_table.select_track(self._selected_track_id)
        self._video_controls.update_position(idx, analysis.timestamp_sec)
        self._timeline.set_active_index(idx)

    def _update_crop_inspector(self, raw_frame: np.ndarray | None, analysis: FrameAnalysis | None) -> None:
        if self._selected_track_id is None or raw_frame is None or analysis is None:
            self._crop_inspector.show_observation(None, None)
            return
        match = next(
            (o for o in analysis.observations if o.track_id == self._selected_track_id),
            None,
        )
        if match is None:
            self._crop_inspector.show_observation(None, None)
            return
        crop = self._service.crop_observation(raw_frame, match, margin=0.12)
        self._crop_inspector.show_observation(match, crop)

    def _on_feedback_correction(self, obs: CowObservation, corrected_label: str) -> None:
        if self._current_raw_frame is None or self._source_path is None:
            return
        try:
            self._service.save_feedback_correction(
                self._current_raw_frame,
                obs,
                corrected_label,
                self._source_path.name,
            )
            total = self._service.feedback_count()
            tr_label = _FEEDBACK_LABELS.get(corrected_label, corrected_label)
            tid = f"#{obs.track_id}" if obs.track_id is not None else ""
            msg = f"Geri bildirim kaydedildi: İnek {tid} → {tr_label} (Toplam {total} kayıt)"
            self._status_label.setText(msg)
            self.toast_requested.emit(msg, "success")
            self.feedback_saved.emit(total)
        except Exception as exc:
            self.toast_requested.emit(f"Geri bildirim kaydedilemedi: {exc}", "error")

    def _step_video(self, delta: int) -> None:
        if self._report is None or self._report.media_kind != MediaKind.VIDEO:
            return
        self._stop_playback()
        self._show_video_step(self._active_step + delta)

    def _toggle_play_shortcut(self) -> None:
        if self._report is not None and self._report.media_kind == MediaKind.VIDEO and self._video_controls.isVisible():
            self._video_controls._on_play_clicked()

    def _handle_escape(self) -> None:
        if self._roi_btn.isChecked():
            self._roi_btn.setChecked(False)
        elif self._zone_btn.isChecked():
            self._zone_btn.setChecked(False)
        elif self._selected_track_id is not None:
            self._selected_track_id = None
            self._obs_table.select_track(None)
            self._crop_inspector.show_observation(None, None)
            self._rerender_current()

    def _on_play_toggled(self, playing: bool) -> None:
        if not playing:
            self._play_timer.stop()
            return
        if self._report is None or len(self._report.frames) < 2:
            self._video_controls.set_playing(False)
            return
        if self._active_step >= len(self._report.frames) - 1:
            self._active_step = 0
        self._update_timer_interval()
        self._play_timer.start()

    def _on_speed_changed(self, speed: float) -> None:
        self._playback_speed = max(0.25, speed)
        if self._play_timer.isActive():
            self._update_timer_interval()

    def _update_timer_interval(self) -> None:
        if self._report and len(self._report.frames) >= 2:
            avg_dt = max(0.04, self._report.duration_sec / max(1, len(self._report.frames) - 1))
        else:
            avg_dt = 0.2
        interval_ms = max(30, int(round((avg_dt / self._playback_speed) * 1000)))
        self._play_timer.setInterval(interval_ms)

    def _advance_playback(self) -> None:
        if self._report is None or not self._report.frames:
            self._stop_playback()
            return
        nxt = self._active_step + 1
        if nxt >= len(self._report.frames):
            self._stop_playback()
            return
        self._show_video_step(nxt)

    def _stop_playback(self) -> None:
        self._play_timer.stop()
        self._video_controls.set_playing(False)

    def _on_canvas_track_clicked(self, track_id: int | None) -> None:
        self._selected_track_id = track_id
        self._obs_table.select_track(track_id)
        self._rerender_current()

    def _on_table_track_selected(self, track_id: int | None) -> None:
        self._selected_track_id = track_id
        self._rerender_current()

    def _on_summary_track_selected(self, track_id: int | None) -> None:
        self._selected_track_id = track_id
        if self._report is not None and self._report.media_kind == MediaKind.VIDEO and track_id is not None:
            current = self._report.frames[self._active_step]
            present_here = any(o.track_id == track_id for o in current.observations)
            if not present_here:
                for step_i, fr in enumerate(self._report.frames):
                    if any(o.track_id == track_id for o in fr.observations):
                        self._stop_playback()
                        self._show_video_step(step_i)
                        return
        self._rerender_current()

    def _rerender_current(self) -> None:
        if self._report is None:
            return
        if self._report.media_kind == MediaKind.IMAGE:
            self._render_image_state(reset_view=False)
        elif self._report.media_kind == MediaKind.VIDEO:
            self._show_video_step(self._active_step)

    def _on_zoom_changed(self, factor: float) -> None:
        self._zoom_reset_btn.setText(f"%{round(factor * 100)}")

    def _on_zone_mode_toggled(self, checked: bool) -> None:
        if checked and self._roi_btn.isChecked():
            self._roi_btn.setChecked(False)
        self._canvas.set_zone_mode(checked)
        if checked:
            self._status_label.setText(
                "İzleme Alanı modu açık: Otomatik tespitin çalışacağı ahır/mera bölgesini çizin (İptal: Esc)."
            )
        else:
            self._status_label.setText("Otomatik tespit modu aktif.")

    def _on_watch_zone_drawn(self, box: BoundingBox) -> None:
        # Video önizleme boyutundan kaynak video çözünürlüğüne ölçekle
        if self._report is not None and self._current_raw_frame is not None:
            ph, pw = self._current_raw_frame.shape[:2]
            self._watch_zone_source = box.scaled_to(pw, ph, self._report.width, self._report.height)
        else:
            self._watch_zone_source = box
        self._canvas.set_manual_roi(None)
        self._clear_roi_btn.setVisible(False)
        self._clear_zone_btn.setVisible(True)
        self._zone_btn.setChecked(False)
        self.toast_requested.emit("İzleme Alanı belirlendi — yalnızca bu bölge analiz ediliyor.", "info")
        self.run_analysis()

    def _clear_watch_zone(self) -> None:
        self._watch_zone_source = None
        self._canvas.set_watch_zone(None)
        self._clear_zone_btn.setVisible(False)
        self.run_analysis()

    def _on_manual_mode_toggled(self, checked: bool) -> None:
        if checked and self._zone_btn.isChecked():
            self._zone_btn.setChecked(False)
        self._canvas.set_manual_mode(checked)
        if checked:
            self._status_label.setText("Manuel Bölge modu açık: Görüntü üzerinde bir dikdörtgen çizin (İptal: Esc).")
        else:
            self._status_label.setText("Otomatik tespit modu aktif.")

    def _on_manual_roi_drawn(self, _box: BoundingBox) -> None:
        self._clear_roi_btn.setVisible(True)
        self._roi_btn.setChecked(False)
        self.run_analysis()

    def _clear_manual_roi(self) -> None:
        self._canvas.set_manual_roi(None)
        self._clear_roi_btn.setVisible(False)
        self.run_analysis()

    def export_media(self) -> None:
        if self._report is None or self._is_busy():
            return
        stem = Path(self._report.source_path).stem
        if self._report.media_kind == MediaKind.IMAGE and self._raw_image is not None:
            dst, _ = QFileDialog.getSaveFileName(
                self, "İşaretli Fotoğrafı Kaydet", f"{stem}_analiz.png", "PNG Görsel (*.png)"
            )
            if dst:
                rendered = self._service.render_frame(self._raw_image, self._report.frames[0])
                self._service.save_image(rendered, Path(dst))
                msg = f"Kaydedildi: {Path(dst).name}"
                self._status_label.setText(msg)
                self.toast_requested.emit(msg, "success")
        elif self._report.media_kind == MediaKind.VIDEO:
            dst, _ = QFileDialog.getSaveFileName(
                self, "İşaretli Videoyu Kaydet", f"{stem}_analiz.mp4", "MP4 Video (*.mp4)"
            )
            if not dst:
                return
            self._stop_playback()
            self._set_busy(True)
            self._progress_bar.setVisible(True)
            self._progress_bar.setValue(0)
            self._cancel_btn.setVisible(True)
            worker = VideoExportWorker(self._service, self._report, Path(dst))
            worker.progress.connect(self._on_video_progress)
            worker.finished_ok.connect(self._on_video_exported)
            worker.cancelled.connect(self._on_analysis_cancelled)
            worker.failed.connect(self._on_analysis_failed)
            self._worker = worker
            worker.start()

    def _on_video_exported(self, saved_path: Path) -> None:
        self._set_busy(False)
        msg = f"İşaretli video kaydedildi: {saved_path.name}"
        self._status_label.setText(msg)
        self.toast_requested.emit(msg, "success")

    def export_report(self) -> None:
        if self._report is None:
            return
        stem = Path(self._report.source_path).stem
        dst, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Analiz Raporunu Dışa Aktar",
            f"{stem}_rapor.json",
            "JSON Raporu (*.json);;CSV Tablosu (*.csv)",
        )
        if not dst:
            return
        out_path = Path(dst)
        fmt = "csv" if (out_path.suffix.lower() == ".csv" or "CSV" in selected_filter) else "json"
        self._service.export_report(self._report, out_path, format_name=fmt)
        msg = f"Rapor dışa aktarıldı: {out_path.name}"
        self._status_label.setText(msg)
        self.toast_requested.emit(msg, "success")

    def _cancel_analysis(self) -> None:
        if isinstance(self._worker, (VideoAnalysisWorker, VideoExportWorker)):
            self._worker.request_cancel()
            self._cancel_btn.setEnabled(False)
            self._status_label.setText("İptal ediliyor…")

    def _is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _set_busy(self, busy: bool) -> None:
        self._open_btn.setEnabled(not busy)
        self._samples_btn.setEnabled(not busy)
        self._rerun_btn.setEnabled(not busy and self._source_path is not None)
        self._roi_btn.setEnabled(not busy)
        self._zone_btn.setEnabled(not busy)
        self._quick_apply.setEnabled(not busy)
        self._export_media_btn.setEnabled(not busy and self._report is not None)
        self._prev_file_btn.setEnabled(not busy and self._sibling_index > 0)
        self._next_file_btn.setEnabled(
            not busy and 0 <= self._sibling_index < len(self._sibling_files) - 1
        )
        if not busy:
            self._progress_bar.setVisible(False)
            self._cancel_btn.setVisible(False)
            self._cancel_btn.setEnabled(True)
            self._worker = None

    def _close_video_reader(self) -> None:
        if self._video_reader is not None:
            self._video_reader.close()
            self._video_reader = None

    def shutdown(self) -> None:
        self._stop_playback()
        if isinstance(self._worker, (VideoAnalysisWorker, VideoExportWorker)) and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
        elif self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        self._close_video_reader()
