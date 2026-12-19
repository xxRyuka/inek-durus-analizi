"""Eğitilmiş ONNX modelleriyle uçtan uca fotoğraf, video, SDK, profil ve negatif testler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cattle_vision import CattleVisionEngine
from cattle_vision.application.factory import create_analysis_service, default_manifest_path
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.events import AnalysisCancelledError

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = default_manifest_path()

pytestmark = pytest.mark.skipif(
    not MANIFEST.is_file(),
    reason="ONNX model manifesti henüz oluşturulmamış.",
)


def test_real_image_automatic_detection_and_export(tmp_path: Path) -> None:
    service, _manifest = create_analysis_service(MANIFEST)
    sample = ROOT / "evaluation" / "photos" / "N001.jpg"
    out_png = tmp_path / "sonuç görseli.png"
    out_json = tmp_path / "rapor.json"
    out_csv = tmp_path / "rapor.csv"

    report, raw, annotated = service.analyze_image(sample, output_image_path=out_png)
    assert out_png.is_file()
    assert annotated.shape == raw.shape
    assert report.frames[0].cow_count >= 1
    assert not np.array_equal(raw, annotated)

    service.export_report(report, out_json, "json")
    service.export_report(report, out_csv, "csv")
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["summary"]["total_observations"] >= 1
    assert out_csv.read_text(encoding="utf-8-sig").startswith("Kare;")


def test_real_video_tracking_and_cancellation(tmp_path: Path) -> None:
    service, _manifest = create_analysis_service(MANIFEST)
    clip = ROOT / "evaluation" / "clips" / "V001.mp4"
    out_mp4 = tmp_path / "duruş videosu.mp4"

    report = service.analyze_video(clip, output_video_path=out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert report.analyzed_frames >= 5
    assert report.total_observations >= 1

    with pytest.raises(AnalysisCancelledError):
        service.analyze_video(clip, output_video_path=tmp_path / "cancel.mp4", is_cancelled=lambda: True)


def test_non_cow_images_produce_zero_false_positives() -> None:
    service, _manifest = create_analysis_service(MANIFEST)
    rng = np.random.default_rng(7)
    for img in (
        np.zeros((320, 480, 3), dtype=np.uint8),
        np.full((320, 480, 3), 255, dtype=np.uint8),
        rng.integers(0, 256, (320, 480, 3), dtype=np.uint8),
    ):
        res = service.pipeline.analyze_frame(img, use_tracking=False)
        assert res.cow_count == 0


def test_sdk_engine_and_fast_profile(tmp_path: Path) -> None:
    sample = ROOT / "evaluation" / "photos" / "N001.jpg"
    engine_acc = CattleVisionEngine(MANIFEST, profile="accurate")
    rep_acc = engine_acc.analyze_image(sample)
    assert rep_acc.frames[0].cow_count >= 1

    if "fast" in engine_acc.manifest.available_profiles():
        engine_fast = CattleVisionEngine(MANIFEST, profile="fast")
        rep_fast = engine_fast.analyze_image(sample)
        assert rep_fast.frames[0].cow_count >= 1
        assert "efficientnet" in engine_fast.active_models["classifier"].lower()


def test_live_profile_reload_via_service() -> None:
    service, manifest = create_analysis_service(MANIFEST)
    if "fast" not in manifest.available_profiles():
        pytest.skip("Fast profil henüz manifestte yok.")
    fast_cfg = PipelineConfig(**service.config.to_dict())
    fast_cfg.model_profile = "fast"
    service.reload_models(fast_cfg)
    assert "efficientnet" in service.pipeline.classifier_name.lower()
