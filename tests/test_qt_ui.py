"""PySide6 (Qt 6) masaüstü arayüzünün headless (offscreen) doğrulama testleri."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from cattle_vision.application.factory import create_analysis_service, default_manifest_path
from cattle_vision.domain.models import PostureLabel
from cattle_vision.infrastructure.settings_store import SettingsStore
from cattle_vision.ui.main_window import MainWindow
from cattle_vision.ui.theme import build_stylesheet

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = default_manifest_path()

pytestmark = pytest.mark.skipif(
    not MANIFEST.is_file(),
    reason="ONNX model manifesti henüz oluşturulmamış.",
)


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet())
    return app


def test_main_window_ux_features_and_persistence(qt_app, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    service, manifest = create_analysis_service(
        MANIFEST,
        config=store.load(),
        feedback_dir=tmp_path / "feedback",
    )
    win = MainWindow(service=service, manifest=manifest, settings_store=store, auto_warmup=False)
    try:
        # 1. İlk açılış ekranı Analiz Stüdyosu olmalı
        assert win._stack.currentIndex() == 0

        # 2. Tüm yan menü sekmeleri sorunsuz açılmalı
        for idx in range(4):
            win._switch_page(idx)
            assert win._stack.currentIndex() == idx
        win._switch_page(0)

        # 3. Toplu analiz önbelleğinden (open_cached_report) Stüdyo'ya anında yükleme + klasör gezintisi
        sample = ROOT / "evaluation" / "photos" / "N001.jpg"
        report, _raw, _annotated = service.analyze_image(sample)
        win.studio_view.open_cached_report(sample, report)
        assert win.studio_view._compare_btn.isEnabled()
        assert len(win.studio_view._sibling_files) > 1

        # 4. Orijinal (B) karşılaştırma toggle çalışmalı
        win.studio_view._compare_btn.setChecked(True)
        assert win.studio_view._show_original is True
        win.studio_view._compare_btn.setChecked(False)

        # 5. Yalnızca Güven eşiği değiştiğinde 0-ms yeniden etiketleme çalışmalı
        win.studio_view._quick_rev.setValue(0.95)
        win.studio_view._apply_quick_thresholds()
        assert win.studio_view._report is not None

        # 6. Seçili inek Kırpım Denetçisi + geri bildirim kaydet & geri al (undo) çalışmalı
        first_obs = report.frames[0].observations[0]
        win.studio_view._on_canvas_track_clicked(first_obs.track_id)
        assert not win.studio_view._crop_inspector.isHidden()
        win.studio_view._on_feedback_correction(first_obs, "standing")
        assert service.feedback_count() == 1
        win.settings_view._undo_last_feedback()
        assert service.feedback_count() == 0

        # 7. Duruş filtresi & İzleme Alanı modu çalışmalı
        win.studio_view._set_posture_filter(PostureLabel.STANDING)
        win.studio_view._set_posture_filter(None)
        win.studio_view._zone_btn.setChecked(True)
        assert win.studio_view._canvas._draw_mode == "watch_zone"
        win.studio_view._zone_btn.setChecked(False)

        # 8. Ayarları uygula & kalıcılığı + public sync_config metodunu doğrula
        win.settings_view._det_conf.setValue(0.35)
        win.settings_view._apply()
        reloaded = store.load()
        assert reloaded.detection_confidence == 0.35
        win.settings_view.sync_config(reloaded)

        # 9. Toast bildirimi görünmeli
        win.show_toast("Test bildirimi", "success")
        assert not win._toast.isHidden()
    finally:
        win.close()


def test_app_entrypoint_bootstrap(qt_app, monkeypatch, tmp_path: Path) -> None:
    """cattle-vision giriş noktasının loglama, exception hook ve pencere kurulumuyla hatasız açıldığını doğrular."""
    from cattle_vision.ui import app as ui_app

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(qt_app, "exec", lambda: 0)
    monkeypatch.setattr(ui_app, "QApplication", lambda _argv: qt_app)

    rc = ui_app.main(manifest_path=MANIFEST)
    assert rc == 0
    assert (tmp_path / "CattleVision" / "logs" / "cattle_vision.log").is_file()
