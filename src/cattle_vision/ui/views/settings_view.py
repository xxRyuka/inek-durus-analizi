"""Ayarlar, Model Profilleri (Hızlı/Hassas), Veto/Çift-Kutu Eşikleri ve Geri Bildirim Yönetimi ekranı."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.config import ModelManifest, PipelineConfig

_PROFILE_TITLES = {
    "accurate": "Yüksek Hassasiyet (ConvNeXt-Tiny)",
    "fast": "Yüksek Hız (EfficientNet-B0)",
}


class SettingsView(QWidget):
    """Model profillerini, çıkarım/veto/IoS eşiklerini, Re-ID takibini ve geri bildirim deposunu yönetir."""

    config_applied = Signal(object, bool)  # PipelineConfig, needs_model_reload
    toast_requested = Signal(str, str)

    def __init__(
        self,
        service: MediaAnalysisService,
        manifest: ModelManifest,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._config = service.config
        self._manifest = manifest
        self._build_ui()
        self.sync_config(self._config)
        self.refresh_runtime_info(self._manifest)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        title = QLabel("Ayarlar ve Modeller")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Model profili, 3 sınıflı sığır doğrulama (not_cow veto), çift-kutu bastırma ve ByteTrack Re-ID parametreleri."
        )
        sub.setObjectName("MutedLabel")
        root.addWidget(title)
        root.addWidget(sub)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # Sol kart: Çıkarım ve takip ayarları
        form_card = QFrame()
        form_card.setObjectName("Card")
        f_outer = QVBoxLayout(form_card)
        f_outer.setContentsMargins(18, 16, 18, 16)
        f_outer.setSpacing(11)

        f_title = QLabel("Analiz, Doğrulama ve Takip Parametreleri")
        f_title.setObjectName("SectionTitle")
        f_outer.addWidget(f_title)

        form = QFormLayout()
        form.setSpacing(8)

        self._profile_combo = QComboBox()
        for key in self._manifest.available_profiles():
            self._profile_combo.addItem(_PROFILE_TITLES.get(key, key), key)
        form.addRow("Duruş Modeli Profili:", self._profile_combo)

        self._det_conf = QDoubleSpinBox()
        self._det_conf.setRange(0.10, 0.90)
        self._det_conf.setSingleStep(0.05)
        self._det_conf.setDecimals(2)
        form.addRow("Sığır Tespit Güven Eşiği:", self._det_conf)

        self._confuser_margin = QDoubleSpinBox()
        self._confuser_margin.setRange(0.00, 0.40)
        self._confuser_margin.setSingleStep(0.02)
        self._confuser_margin.setDecimals(2)
        self._confuser_margin.setToolTip(
            "İnsan/at/koyun sınıflarını elemek için P(sığır) − max P(diğer) minimum farkı"
        )
        form.addRow("Karıştırıcı Eleme Marjı:", self._confuser_margin)

        self._ios_thresh = QDoubleSpinBox()
        self._ios_thresh.setRange(0.50, 1.00)
        self._ios_thresh.setSingleStep(0.05)
        self._ios_thresh.setDecimals(2)
        self._ios_thresh.setToolTip(
            "Tek inek üstünde oluşan iç içe/kısmi çift kutuları bastırma kapsama eşiği (IoS)"
        )
        form.addRow("Çift Kutu Bastırma (IoS):", self._ios_thresh)

        self._not_cow_thresh = QDoubleSpinBox()
        self._not_cow_thresh.setRange(0.00, 0.95)
        self._not_cow_thresh.setSingleStep(0.05)
        self._not_cow_thresh.setDecimals(2)
        self._not_cow_thresh.setToolTip(
            "2. aşama sınıflandırıcının sığır olmayan (insan/hayvan/nesne) tespiti reddetme eşiği"
        )
        form.addRow("Sığır Değil Veto Eşiği:", self._not_cow_thresh)

        self._review_thresh = QDoubleSpinBox()
        self._review_thresh.setRange(0.50, 0.95)
        self._review_thresh.setSingleStep(0.05)
        self._review_thresh.setDecimals(2)
        form.addRow("Belirsiz Duruş Güven Eşiği:", self._review_thresh)

        self._sample_fps = QDoubleSpinBox()
        self._sample_fps.setRange(1.0, 30.0)
        self._sample_fps.setSingleStep(1.0)
        self._sample_fps.setDecimals(1)
        self._sample_fps.setSuffix(" kare/sn")
        form.addRow("Video Örnekleme Hızı:", self._sample_fps)

        self._ema_alpha = QDoubleSpinBox()
        self._ema_alpha.setRange(0.10, 1.00)
        self._ema_alpha.setSingleStep(0.05)
        self._ema_alpha.setDecimals(2)
        form.addRow("Zamansal Yumuşatma (EMA α):", self._ema_alpha)

        self._min_hits = QSpinBox()
        self._min_hits.setRange(1, 5)
        self._min_hits.setToolTip("Düşük güvenli bir tespitin kalıcı #ID alması için gereken ardışık kare sayısı")
        form.addRow("Takip Onay Eşiği (Kare):", self._min_hits)

        self._tracking_chk = QCheckBox("Kimlik takibini etkinleştir (ByteTrack ID)")
        form.addRow("Video Takibi:", self._tracking_chk)

        self._reid_chk = QCheckBox("Görsel Re-ID ile kapanma sonrası kimlik kurtarma")
        form.addRow("Görsel Re-ID:", self._reid_chk)

        self._provider = QComboBox()
        self._provider.addItems(["auto", "dml", "cuda", "cpu"])
        form.addRow("ONNX Çalıştırma Sağlayıcısı:", self._provider)

        f_outer.addLayout(form)

        providers_text = ", ".join(self._service.available_execution_providers())
        self._prov_lbl = QLabel()
        self._prov_lbl.setObjectName("MutedLabel")
        self._prov_lbl.setWordWrap(True)
        self._prov_avail_text = providers_text
        f_outer.addWidget(self._prov_lbl)

        btn_row = QHBoxLayout()
        self._save_btn = QPushButton("Ayarları Uygula ve Kaydet")
        self._save_btn.setObjectName("PrimaryButton")
        self._save_btn.clicked.connect(self._apply)
        self._reset_btn = QPushButton("Varsayılanlara Dön")
        self._reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(self._save_btn)
        btn_row.addWidget(self._reset_btn)
        btn_row.addStretch(1)
        f_outer.addLayout(btn_row)

        self._feedback_status = QLabel("")
        self._feedback_status.setObjectName("MutedLabel")
        f_outer.addWidget(self._feedback_status)
        f_outer.addStretch(1)

        # Sağ kart: Aktif Model Manifesti, Geri Bildirim & 2. Kilometre Taşı
        info_card = QFrame()
        info_card.setObjectName("Card")
        i_layout = QVBoxLayout(info_card)
        i_layout.setContentsMargins(18, 16, 18, 16)
        i_layout.setSpacing(10)

        self._m_title = QLabel()
        self._m_title.setObjectName("SectionTitle")
        i_layout.addWidget(self._m_title)

        self._details_lbl = QLabel()
        self._details_lbl.setWordWrap(True)
        self._details_lbl.setStyleSheet("background: transparent; line-height: 1.5;")
        i_layout.addWidget(self._details_lbl)

        bench = self._manifest.metrics.get("independent_benchmark", {})
        if bench:
            hamk = bench.get("hamk_test_gt_boxes", {})
            fresh_auto = bench.get("fresh_97_photos_auto", {})
            fresh_gt = bench.get("fresh_97_photos_gt_box", {})
            clips_auto = bench.get("clips_24_auto", {})
            neg = bench.get("negative_non_cow_test", {})
            real_neg = bench.get("real_negative_sheep_horse_barn_test", {})
            real_neg_line = ""
            if real_neg:
                real_neg_line = (
                    f"<br>• Gerçek Negatif Test (At/Koyun/Boş Ahır): "
                    f"{real_neg.get('clean_zero_fp', 0)}/{real_neg.get('tested_images', 0)} sıfır yanlış alarm"
                )
            bench_lbl = QLabel(
                "<b>Bağımsız Test Özeti:</b><br>"
                f"• HAMK Ahır Testi: Doğruluk %{hamk.get('accuracy', 0) * 100:.1f} · "
                f"Macro F1 %{hamk.get('macro_f1', 0) * 100:.1f}<br>"
                f"• 97 Yeni Fotoğraf (Kutu): %{fresh_gt.get('accuracy', 0) * 100:.1f} · "
                f"Tam Otomatik: %{fresh_auto.get('accuracy', 0) * 100:.1f} "
                f"(Tespit %{fresh_auto.get('detection_rate', 0) * 100:.0f})<br>"
                f"• 24 Yeni Video Klibi (Otomatik): %{clips_auto.get('accuracy', 0) * 100:.1f}<br>"
                f"• İneksiz Negatif Test: {'Geçti (0 yanlış alarm)' if neg.get('passed') else 'Uyarı'}"
                f"{real_neg_line}"
            )
            bench_lbl.setWordWrap(True)
            bench_lbl.setStyleSheet("color: #CBD5E1; background: #0E1726; padding: 10px; border-radius: 8px;")
            i_layout.addWidget(bench_lbl)

        # Aktif öğrenme / geri bildirim yönetim kartı
        fb_card = QFrame()
        fb_card.setObjectName("KpiCard")
        fb_lay = QVBoxLayout(fb_card)
        fb_lay.setContentsMargins(12, 9, 12, 9)
        fb_lay.setSpacing(6)
        fb_head = QLabel("Yerel Geri Bildirim Deposu (Aktif Öğrenme)")
        fb_head.setStyleSheet("color: #93C5FD; font-weight: 700; background: transparent;")
        self._fb_count_lbl = QLabel()
        self._fb_count_lbl.setWordWrap(True)
        self._fb_count_lbl.setObjectName("MutedLabel")

        fb_btns = QHBoxLayout()
        fb_btns.setSpacing(6)
        self._open_fb_btn = QPushButton("Klasörü Aç")
        self._open_fb_btn.setObjectName("MicroButton")
        self._open_fb_btn.clicked.connect(self._open_feedback_folder)
        self._undo_fb_btn = QPushButton("Son Kaydı Geri Al")
        self._undo_fb_btn.setObjectName("MicroButton")
        self._undo_fb_btn.clicked.connect(self._undo_last_feedback)
        fb_btns.addWidget(self._open_fb_btn)
        fb_btns.addWidget(self._undo_fb_btn)
        fb_btns.addStretch(1)

        fb_lay.addWidget(fb_head)
        fb_lay.addWidget(self._fb_count_lbl)
        fb_lay.addLayout(fb_btns)
        i_layout.addWidget(fb_card)

        # 2. Kilometre Taşı genişleme kartı
        roadmap = QFrame()
        roadmap.setObjectName("KpiCard")
        r_layout = QVBoxLayout(roadmap)
        r_layout.setContentsMargins(12, 9, 12, 9)
        r_title = QLabel("Modül Mimarisi · SDK & 2. Kilometre Taşı Hazır")
        r_title.setStyleSheet("color: #6EE7B7; font-weight: 700; background: transparent;")
        r_desc = QLabel(
            "CattleVisionEngine Python SDK'sı ve BehaviorAnalyzer protokolü çekirdeğe entegredir. "
            "Sürü Yönetim Sistemi entegrasyonu ve geviş getirme/otlama modülleri mevcut arayüz değişmeden bağlanabilir."
        )
        r_desc.setWordWrap(True)
        r_desc.setObjectName("MutedLabel")
        r_layout.addWidget(r_title)
        r_layout.addWidget(r_desc)
        i_layout.addWidget(roadmap)
        i_layout.addStretch(1)

        cols.addWidget(form_card, stretch=1)
        cols.addWidget(info_card, stretch=1)
        root.addLayout(cols, stretch=1)

    def sync_config(self, cfg: PipelineConfig) -> None:
        self._config = cfg
        for idx in range(self._profile_combo.count()):
            if self._profile_combo.itemData(idx) == cfg.model_profile:
                self._profile_combo.setCurrentIndex(idx)
                break
        self._det_conf.setValue(cfg.detection_confidence)
        self._confuser_margin.setValue(cfg.confuser_margin)
        self._ios_thresh.setValue(cfg.nested_ios_threshold)
        self._not_cow_thresh.setValue(cfg.not_cow_threshold)
        self._review_thresh.setValue(cfg.review_threshold)
        self._sample_fps.setValue(cfg.video_sample_fps)
        self._ema_alpha.setValue(cfg.temporal_ema_alpha)
        self._min_hits.setValue(cfg.tracker_min_hits)
        self._tracking_chk.setChecked(cfg.enable_tracking)
        self._reid_chk.setChecked(cfg.enable_reid_tracking)
        p_idx = self._provider.findText(cfg.execution_provider)
        if p_idx >= 0:
            self._provider.setCurrentIndex(p_idx)

    def refresh_runtime_info(self, manifest: ModelManifest) -> None:
        self._manifest = manifest
        active_prov = self._service.active_execution_provider()
        self._prov_lbl.setText(
            f"Aktif donanım: {active_prov}  ·  Mevcut: {self._prov_avail_text}"
        )
        self._m_title.setText(f"Aktif Model Paketi (v{manifest.version})")
        det = manifest.detector
        clf = manifest.resolve_classifier_spec(self._config.model_profile)
        profiles_str = ", ".join(manifest.available_profiles())
        veto_txt = "Aktif (3 sınıf: Yatıyor/Ayakta/Sığır Değil)" if "not_cow" in clf.class_order else "2 sınıf"
        self._details_lbl.setText(
            f"<b>1. Aşama — Sığır Dedektörü:</b> {det.architecture} ({det.path}, {det.input_size}×{det.input_size})<br>"
            f"<b>2. Aşama — Duruş + Doğrulama:</b> {clf.architecture} ({clf.path}) · {veto_txt}<br>"
            f"<b>Aktif Profil / Profiller:</b> {self._config.model_profile} ({profiles_str}) · Kalibrasyon T={clf.temperature:.3f}<br>"
            f"<b>Takip:</b> ByteTrack (Onay Kapılı) + Görsel Re-ID (768/1280-D kosinüs gömme)"
        )
        self.set_feedback_count(self._service.feedback_count())

    def set_feedback_count(self, count: int) -> None:
        self._fb_count_lbl.setText(
            f"Kayıtlı düzeltme örneği: {count} adet. Bu kayıtlar bir sonraki eğitimde `prepare_datasets.py` tarafından otomatik okunur."
        )
        self._undo_fb_btn.setEnabled(count > 0)

    def _open_feedback_folder(self) -> None:
        folder = self._service.feedback_dir()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _undo_last_feedback(self) -> None:
        if self._service.undo_last_feedback():
            count = self._service.feedback_count()
            self.set_feedback_count(count)
            self.toast_requested.emit(f"Son geri bildirim kaydı geri alındı (Kalan: {count}).", "info")

    def _apply(self) -> None:
        selected_profile = str(self._profile_combo.currentData() or "accurate")
        selected_provider = self._provider.currentText()
        needs_reload = (
            selected_profile != self._config.model_profile
            or selected_provider != self._config.execution_provider
        )
        updated = replace(
            self._config,
            detection_confidence=round(self._det_conf.value(), 2),
            confuser_margin=round(self._confuser_margin.value(), 2),
            nested_ios_threshold=round(self._ios_thresh.value(), 2),
            not_cow_threshold=round(self._not_cow_thresh.value(), 2),
            review_threshold=round(self._review_thresh.value(), 2),
            video_sample_fps=round(self._sample_fps.value(), 1),
            enable_tracking=self._tracking_chk.isChecked(),
            enable_reid_tracking=self._reid_chk.isChecked(),
            temporal_ema_alpha=round(self._ema_alpha.value(), 2),
            tracker_min_hits=int(self._min_hits.value()),
            execution_provider=selected_provider,
            model_profile=selected_profile,
        )
        self._config = updated
        self.config_applied.emit(updated, needs_reload)
        self._feedback_status.setText(
            "Modeller yeniden yüklendi ve ayarlar kaydedildi." if needs_reload else "Ayarlar uygulandı ve kaydedildi."
        )

    def _reset_defaults(self) -> None:
        defaults = replace(
            self._manifest.default_pipeline_config(),
            recent_files=list(self._config.recent_files),
        )
        self.sync_config(defaults)
        self._apply()
