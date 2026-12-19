"""CattleVision ana penceresi — Sol navigasyon, sessiz GPU ön-ısıtma, canlı profil yenileme ve Toast bildirimleri."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QCursor, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.core.interfaces import ConfigRepository
from cattle_vision.domain.config import ModelManifest, PipelineConfig
from cattle_vision.domain.models import MediaAnalysisReport
from cattle_vision.ui.views.batch_view import BatchView
from cattle_vision.ui.views.live_view import LiveView
from cattle_vision.ui.views.settings_view import SettingsView
from cattle_vision.ui.views.studio_view import StudioView
from cattle_vision.ui.widgets.toast import ToastBanner
from cattle_vision.ui.workers import WarmUpWorker


class MainWindow(QMainWindow):
    """Ürün odaklı sol menülü PySide6 (Qt 6) masaüstü kabuğu."""

    def __init__(
        self,
        service: MediaAnalysisService,
        manifest: ModelManifest,
        settings_store: ConfigRepository,
        *,
        auto_warmup: bool = True,
    ) -> None:
        super().__init__()
        self._service = service
        self._manifest = manifest
        self._settings_store = settings_store
        self._warmup_worker: WarmUpWorker | None = None

        self.setWindowTitle(f"CattleVision · Sığır Duruş Analizi (v{manifest.version})")
        self.setMinimumSize(1180, 750)
        self.resize(1380, 860)

        self._build_ui()
        self._toast = ToastBanner(self)
        if auto_warmup:
            QTimer.singleShot(150, self._start_gpu_warmup)

    def _build_ui(self) -> None:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Sol navigasyon kenar çubuğu
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(226)
        s_layout = QVBoxLayout(sidebar)
        s_layout.setContentsMargins(14, 18, 14, 16)
        s_layout.setSpacing(6)

        brand = QLabel("CattleVision")
        brand.setObjectName("AppTitle")
        brand_sub = QLabel(f"Sığır Duruş Analizi · v{self._manifest.version}")
        brand_sub.setObjectName("AppSubtitle")
        s_layout.addWidget(brand)
        s_layout.addWidget(brand_sub)
        s_layout.addSpacing(18)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)

        self._stack = QStackedWidget()
        self.studio_view = StudioView(self._service)
        self.batch_view = BatchView(self._service)
        self.live_view = LiveView(self._service)
        self.settings_view = SettingsView(self._service, self._manifest)

        self.batch_view.open_in_studio.connect(self._open_file_in_studio)
        self.settings_view.config_applied.connect(self._on_config_applied)
        self.studio_view.config_changed_externally.connect(self._on_studio_config_changed)
        self.studio_view.feedback_saved.connect(self.settings_view.set_feedback_count)
        self.live_view.feedback_saved.connect(self.settings_view.set_feedback_count)

        self.studio_view.toast_requested.connect(self.show_toast)
        self.batch_view.toast_requested.connect(self.show_toast)
        self.live_view.toast_requested.connect(self.show_toast)
        self.settings_view.toast_requested.connect(self.show_toast)

        pages = (
            ("Analiz Stüdyosu", self.studio_view),
            ("Toplu Analiz", self.batch_view),
            ("Canlı Kamera", self.live_view),
            ("Ayarlar ve Modeller", self.settings_view),
        )
        self._nav_buttons: list[QPushButton] = []
        for idx, (label, widget) in enumerate(pages):
            self._stack.addWidget(widget)
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            self._nav_group.addButton(btn, idx)
            self._nav_buttons.append(btn)
            s_layout.addWidget(btn)

        s_layout.addStretch(1)

        # Alt sistem durum kartı
        status_card = QFrame()
        status_card.setObjectName("KpiCard")
        sc_layout = QVBoxLayout(status_card)
        sc_layout.setContentsMargins(10, 8, 10, 8)
        sc_layout.setSpacing(2)
        sc_title = QLabel("Çalışma Motoru")
        sc_title.setStyleSheet("color: #6EE7B7; font-size: 11px; font-weight: 700; background: transparent;")
        self._runtime_badge = QLabel()
        self._runtime_badge.setObjectName("AppSubtitle")
        self._runtime_badge.setWordWrap(True)
        sc_layout.addWidget(sc_title)
        sc_layout.addWidget(self._runtime_badge)
        s_layout.addWidget(status_card)
        self._refresh_sidebar_status()

        layout.addWidget(sidebar)
        layout.addWidget(self._stack, stretch=1)
        self.setCentralWidget(container)

        self._switch_page(0)

    def _start_gpu_warmup(self) -> None:
        if self._warmup_worker is not None and self._warmup_worker.isRunning():
            return
        self._warmup_worker = WarmUpWorker(self._service)
        self._warmup_worker.finished.connect(self._on_warmup_done)
        self._warmup_worker.start()

    def _on_warmup_done(self) -> None:
        self._warmup_worker = None

    def _refresh_sidebar_status(self) -> None:
        prov = self._service.active_execution_provider()
        hw = "GPU (DirectML)" if "Dml" in prov else ("GPU (CUDA)" if "CUDA" in prov else "CPU")
        prof = "Hızlı" if self._service.config.model_profile == "fast" else "Hassas"
        self._runtime_badge.setText(f"{hw} · {prof} Profil\nYatıyor / Ayakta · ByteTrack")

    def show_toast(self, message: str, level: str = "success") -> None:
        if hasattr(self, "_toast"):
            self._toast.show_message(message, level=level)

    def _switch_page(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        if 0 <= index < len(self._nav_buttons):
            self._nav_buttons[index].setChecked(True)

    def _open_file_in_studio(self, path: Path, cached_report: MediaAnalysisReport | None = None) -> None:
        self._switch_page(0)
        self.studio_view.open_cached_report(path, cached_report)

    def _on_config_applied(self, config: PipelineConfig, needs_reload: bool) -> None:
        if needs_reload:
            QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
            try:
                reloaded_manifest = self._service.reload_models(config)
                if reloaded_manifest is not None:
                    self._manifest = reloaded_manifest
            except Exception as exc:
                self.show_toast(f"Model yeniden yüklenemedi: {exc}", "error")
                return
            finally:
                QApplication.restoreOverrideCursor()
            self.studio_view.refresh_model_info()
            self.settings_view.refresh_runtime_info(self._manifest)
            self._refresh_sidebar_status()
            self._start_gpu_warmup()
            self.show_toast(
                f"Model profili güncellendi ({config.model_profile} · {self._service.active_execution_provider()})",
                "success",
            )
        else:
            self._service.update_config(config)
            self.show_toast("Ayarlar uygulandı ve kaydedildi.", "success")

        self.studio_view.sync_config_controls(config)
        self._settings_store.save(config)

    def _on_studio_config_changed(self, config: PipelineConfig) -> None:
        self.settings_view.sync_config(config)
        self._settings_store.save(config)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast.reposition()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._warmup_worker is not None and self._warmup_worker.isRunning():
            self._warmup_worker.wait(3000)
        self.studio_view.shutdown()
        self.batch_view.shutdown()
        self.live_view.shutdown()
        super().closeEvent(event)
