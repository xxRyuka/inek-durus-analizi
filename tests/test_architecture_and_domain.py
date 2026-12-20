"""Katman sınırları, domain geometrisi, takipçi ve soyut boru hattı birim testleri."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from cattle_vision.application.pipeline import (
    AnalysisPipeline,
    build_track_summaries,
    reapply_review_threshold,
)
from cattle_vision.core.registry import ComponentRegistry
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.models import (
    BehaviorLabel,
    BehaviorPrediction,
    BoundingBox,
    Detection,
    MediaAnalysisReport,
    MediaKind,
    PostureClassification,
    PostureLabel,
)
from cattle_vision.infrastructure.inference.yolo_detector import YoloOnnxDetector
from cattle_vision.infrastructure.persistence.feedback_store import FeedbackStore
from cattle_vision.infrastructure.tracking.byte_reid_tracker import ByteReIdTracker
from cattle_vision.infrastructure.tracking.iou_tracker import IouObjectTracker

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "cattle_vision"


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
                if alias.name.startswith("cattle_vision."):
                    roots.add(".".join(alias.name.split(".")[:2]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
            if node.module.startswith("cattle_vision."):
                roots.add(".".join(node.module.split(".")[:2]))
    return roots


def test_domain_layer_has_zero_external_dependencies() -> None:
    forbidden = {
        "cv2", "numpy", "onnxruntime", "PySide6", "PIL", "torch",
        "cattle_vision.core", "cattle_vision.infrastructure",
        "cattle_vision.application", "cattle_vision.ui",
    }
    for file in (SRC_ROOT / "domain").rglob("*.py"):
        imports = _imported_roots(file)
        assert not (imports & forbidden), f"{file.name} yasak bağımlılık içeriyor: {imports & forbidden}"


def test_core_layer_depends_only_on_domain() -> None:
    forbidden = {
        "cv2", "onnxruntime", "PySide6", "PIL", "torch",
        "cattle_vision.infrastructure", "cattle_vision.application", "cattle_vision.ui",
    }
    for file in (SRC_ROOT / "core").rglob("*.py"):
        imports = _imported_roots(file)
        assert not (imports & forbidden), f"{file.name} yasak bağımlılık içeriyor: {imports & forbidden}"


def test_application_and_infrastructure_never_import_qt() -> None:
    for layer in ("application", "infrastructure"):
        for file in (SRC_ROOT / layer).rglob("*.py"):
            imports = _imported_roots(file)
            assert "PySide6" not in imports, f"{file} UI katmanına (PySide6) bağımlı olmamalı"
            assert "cattle_vision.ui" not in imports


def test_application_core_never_imports_infrastructure() -> None:
    """Yalnızca Composition Root (factory.py) somut altyapı adaptörlerini bağlar; pipeline/services portlara bağlıdır."""
    forbidden = {
        "cv2",
        "onnxruntime",
        "PIL",
        "PySide6",
        "cattle_vision.infrastructure",
        "cattle_vision.ui",
    }
    for file in (SRC_ROOT / "application").rglob("*.py"):
        if file.name in {"factory.py", "__init__.py"}:
            continue
        imports = _imported_roots(file)
        assert not (imports & forbidden), (
            f"{file.name} somut altyapı bağımlılığı içeriyor (Port kullanmalı): {imports & forbidden}"
        )


def test_ui_layer_never_imports_cv2_or_infrastructure_internals() -> None:
    """UI katmanı OpenCV, altyapı ve Composition Root'tan izoledir (yalnızca app.py başlatıcıdır)."""
    for file in (SRC_ROOT / "ui").rglob("*.py"):
        imports = _imported_roots(file)
        assert "cv2" not in imports, f"{file.name} doğrudan cv2 import etmemeli"
        assert "onnxruntime" not in imports, f"{file.name} doğrudan onnxruntime import etmemeli"
        if file.name != "app.py":
            assert "cattle_vision.infrastructure" not in imports, (
                f"{file.name} doğrudan infrastructure katmanını import etmemeli; MediaAnalysisService kullanmalı"
            )
            source = file.read_text(encoding="utf-8")
            assert "cattle_vision.application.factory" not in source, (
                f"{file.name} Composition Root'u (application.factory) import etmemeli"
            )


def test_bounding_box_geometry() -> None:
    a = BoundingBox(10, 20, 110, 120)
    b = BoundingBox(60, 20, 160, 120)
    assert a.width == 100 and a.height == 100
    assert pytest.approx(a.iou(b), abs=1e-4) == 5000 / 15000
    assert a.contains_point(50, 50)
    assert not a.contains_point(5, 50)
    clamped = BoundingBox(-20, -10, 500, 400).clamp(200, 150)
    assert clamped == BoundingBox(0, 0, 200, 150)
    scaled = a.scaled_to(200, 100, 400, 200)
    assert scaled == BoundingBox(20, 40, 220, 240)


def test_registry_register_and_create() -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("test")
    reg.register("alpha", lambda suffix: f"ok-{suffix}")
    assert "alpha" in reg
    assert reg.create("ALPHA", "1") == "ok-1"
    with pytest.raises(KeyError):
        reg.create("missing")


def test_iou_tracker_maintains_stable_ids() -> None:
    tracker = IouObjectTracker(iou_threshold=0.25, max_missed=3)
    d1 = Detection(BoundingBox(10, 10, 110, 110), 0.9)
    d2 = Detection(BoundingBox(200, 10, 300, 110), 0.85)

    t0 = tracker.update([d1, d2], frame_index=0)
    ids0 = [tid for tid, _ in t0]
    assert ids0 == [1, 2]

    # Hafif kaydırılmış tespitler aynı ID'leri korumalı
    d1_next = Detection(BoundingBox(18, 12, 118, 112), 0.9)
    d2_next = Detection(BoundingBox(205, 14, 305, 114), 0.88)
    t1 = tracker.update([d1_next, d2_next], frame_index=1)
    assert [tid for tid, _ in t1] == [1, 2]

    # max_missed sonrası süresi dolmalı
    for f in range(2, 7):
        tracker.update([], frame_index=f)
    t_new = tracker.update([d1], frame_index=7)
    assert t_new[0][0] == 3


class _FakeDetector:
    name = "fake-det"

    def __init__(self, boxes: list[BoundingBox]) -> None:
        self._boxes = boxes

    def detect(self, frame, confidence_threshold=None):
        return [Detection(b, 0.95) for b in self._boxes]


class _SequenceClassifier:
    name = "fake-clf"

    def __init__(self, sequence: list[tuple[float, float]]) -> None:
        self._seq = list(sequence)
        self._idx = 0

    def classify_batch(self, crops, review_threshold=None):
        thresh = 0.65 if review_threshold is None else review_threshold
        out = []
        for _ in crops:
            ly, st = self._seq[min(self._idx, len(self._seq) - 1)]
            self._idx += 1
            raw = PostureLabel.LYING if ly >= st else PostureLabel.STANDING
            conf = max(ly, st)
            lbl = raw if conf >= thresh else PostureLabel.UNCERTAIN
            out.append(
                PostureClassification(
                    label=lbl,
                    raw_label=raw,
                    confidence=conf,
                    probabilities={PostureLabel.LYING: ly, PostureLabel.STANDING: st},
                )
            )
        return out


class _FakeBehaviorAnalyzer:
    name = "fake-behavior"

    def analyze_track(self, track_id, recent_crops, fps):
        return BehaviorPrediction(label=BehaviorLabel.RUMINATING, confidence=0.88, window_frames=len(recent_crops))

    def reset(self):
        pass


def test_pipeline_temporal_smoothing_and_behavior_hook() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    det = _FakeDetector([BoundingBox(20, 20, 140, 140)])
    # 3 kare kararlı Ayakta, 4. karede tek karelik gürültülü Yatıyor, 5. kare tekrar Ayakta
    clf = _SequenceClassifier(
        [(0.10, 0.90), (0.08, 0.92), (0.12, 0.88), (0.62, 0.38), (0.10, 0.90)]
    )
    cfg = PipelineConfig(temporal_ema_alpha=0.40, review_threshold=0.60, enable_behavior_module=True)
    pipe = AnalysisPipeline(
        detector=det,
        classifier=clf,
        tracker=IouObjectTracker(),
        behavior_analyzer=_FakeBehaviorAnalyzer(),
        config=cfg,
    )

    frames = [
        pipe.analyze_frame(frame, frame_index=i, timestamp_sec=i * 0.2, use_tracking=True)
        for i in range(5)
    ]
    # EMA sayesinde 4. karedeki tekil gürültü anlık yanlış "Yatıyor" geçişi üretmemeli
    labels = [fr.observations[0].posture.label for fr in frames]
    assert all(lbl == PostureLabel.STANDING for lbl in labels)
    # 2. kilometre taşı eklenti yuvası çıktıyı eklemiş olmalı
    assert frames[-1].observations[0].behavior is not None
    assert frames[-1].observations[0].behavior.label == BehaviorLabel.RUMINATING

    summaries = build_track_summaries(frames)
    assert len(summaries) == 1
    assert summaries[0].dominant_posture == PostureLabel.STANDING
    assert summaries[0].transitions == 0


def test_byte_reid_tracker_low_conf_and_occlusion_rescue() -> None:
    tracker = ByteReIdTracker(iou_threshold=0.20, max_missed=10, use_reid=True)
    emb_cow_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_cow_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    d_a = Detection(BoundingBox(20, 20, 120, 120), 0.90)
    d_b = Detection(BoundingBox(250, 20, 350, 120), 0.88)
    r0 = tracker.update([d_a, d_b], frame_index=0, embeddings=[emb_cow_a, emb_cow_b])
    assert [tid for tid, _ in r0] == [1, 2]

    # 2. Aşama ByteTrack: İnek #1 güveni geçici düşse bile (0.28) kimliğini korumalı
    d_a_low = Detection(BoundingBox(26, 22, 126, 122), 0.28)
    r1 = tracker.update([d_a_low, d_b], frame_index=1, embeddings=[emb_cow_a, emb_cow_b])
    ids1 = {round(d.bbox.x1): tid for tid, d in r1}
    assert ids1[26] == 1 and ids1[250] == 2

    # Kapanma simülasyonu: İnek #1 iki kare kaybolsun, sonra hafif kaymış konumda aynı Re-ID gömmesiyle dönsün
    tracker.update([d_b], frame_index=2, embeddings=[emb_cow_b])
    tracker.update([d_b], frame_index=3, embeddings=[emb_cow_b])

    d_a_back = Detection(BoundingBox(145, 35, 245, 135), 0.86)  # Eski kutuyla IoU=0 ama Re-ID aynı!
    emb_a_noisy = np.array([0.98, 0.05, 0.0, 0.0], dtype=np.float32)
    emb_a_noisy /= np.linalg.norm(emb_a_noisy)
    r4 = tracker.update([d_a_back, d_b], frame_index=4, embeddings=[emb_a_noisy, emb_cow_b])
    ids4 = {round(d.bbox.x1): tid for tid, d in r4}
    assert ids4[145] == 1, "Görsel Re-ID kapanma sonrası aynı kimliği kurtarmalıydı"
    assert ids4[250] == 2


def test_feedback_store_saves_crop_and_jsonl(tmp_path: Path) -> None:
    from cattle_vision.domain.models import CowObservation

    store = FeedbackStore(tmp_path / "feedback")
    assert store.count_entries() == 0
    frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    obs = CowObservation(
        track_id=7,
        detection=Detection(BoundingBox(20, 20, 140, 140), 0.82),
        posture=PostureClassification(
            label=PostureLabel.STANDING,
            raw_label=PostureLabel.STANDING,
            confidence=0.78,
            probabilities={PostureLabel.LYING: 0.22, PostureLabel.STANDING: 0.78},
        ),
    )
    saved = store.save_correction(frame, obs, "lying", "test_barn.jpg")
    assert saved.is_file()
    assert store.count_entries() == 1
    assert (tmp_path / "feedback" / "feedback.jsonl").is_file()
    assert store.undo_last() is True
    assert store.count_entries() == 0
    assert not saved.exists()


def test_nested_ios_duplicate_suppression() -> None:
    # 1) Tek inek + içinde kalan küçük kafa/gövde parçası (IoS=1.0, IoU=0.25) + ayrı komşu inek
    full_cow = Detection(BoundingBox(100, 100, 300, 300), 0.85)
    nested_part = Detection(BoundingBox(120, 120, 220, 220), 0.45)
    neighbor_cow = Detection(BoundingBox(280, 110, 480, 310), 0.78)  # Hafif sınır örtüşmesi (~%9)
    kept = YoloOnnxDetector._suppress_nested_duplicates([full_cow, neighbor_cow, nested_part], ios_threshold=0.80)
    assert len(kept) == 2
    assert full_cow in kept and neighbor_cow in kept and nested_part not in kept

    # 2) Birleşik Grup Kutusu Reddi: 2 ayrı ineği kapsayan dev kutunun güveni daha yüksek bile olsa
    #    dev grup kutusu elenmeli, 2 bireysel inek korunmalı!
    merged_group = Detection(BoundingBox(100, 100, 420, 300), 0.82)
    cow_left = Detection(BoundingBox(105, 108, 255, 295), 0.62)
    cow_right = Detection(BoundingBox(265, 112, 415, 296), 0.54)
    kept_multi = YoloOnnxDetector._suppress_nested_duplicates(
        [merged_group, cow_left, cow_right], ios_threshold=0.80
    )
    assert len(kept_multi) == 2
    assert cow_left in kept_multi and cow_right in kept_multi and merged_group not in kept_multi


def test_stage2_not_cow_veto_and_watch_zone() -> None:
    class _VetoClassifier:
        name = "veto-clf"

        def classify_batch_with_embeddings(self, crops, review_threshold=None):
            # Kısa kutu (h<=150) gerçek inek, uzun kutu (h>150) insan/sığır değil (not_cow_prob=0.92)
            out = []
            for crop in crops:
                if crop.shape[0] <= 150:
                    out.append(
                        PostureClassification(
                            PostureLabel.STANDING,
                            PostureLabel.STANDING,
                            0.91,
                            {PostureLabel.LYING: 0.09, PostureLabel.STANDING: 0.91},
                            not_cow_prob=0.02,
                        )
                    )
                else:
                    out.append(
                        PostureClassification(
                            PostureLabel.STANDING,
                            PostureLabel.STANDING,
                            0.80,
                            {PostureLabel.LYING: 0.20, PostureLabel.STANDING: 0.80},
                            not_cow_prob=0.92,
                        )
                    )
            return out, [None] * len(crops)

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    det = _FakeDetector([BoundingBox(20, 20, 120, 140), BoundingBox(200, 20, 300, 180)])
    pipe = AnalysisPipeline(det, _VetoClassifier(), config=PipelineConfig(not_cow_threshold=0.50))

    # Otomatik modda 2. kutu not_cow=0.92 ile veto edilmeli
    res = pipe.analyze_frame(frame, use_tracking=False)
    assert res.cow_count == 1
    assert res.observations[0].detection.bbox.x1 == 20

    # İzleme Alanı sadece sağ yarımdayken soldaki inek filtrelenmeli
    res_zone = pipe.analyze_frame(frame, watch_zone=BoundingBox(180, 0, 400, 300), use_tracking=False)
    assert res_zone.cow_count == 0

    # 0-ms eşik yenileme testi (review_threshold=0.95 -> Belirsiz olmalı)
    rep = MediaAnalysisReport("a.jpg", MediaKind.IMAGE, 400, 300, 0.0, 1, 1, 0.0, [res], [])
    reapplied = reapply_review_threshold(rep, 0.95)
    assert reapplied.frames[0].observations[0].posture.label == PostureLabel.UNCERTAIN


def test_byte_reid_tracker_tentative_ghost_filtering() -> None:
    tracker = ByteReIdTracker(iou_threshold=0.25, max_missed=8, min_hits=2, instant_confirm_conf=0.65)
    ghost = Detection(BoundingBox(50, 50, 120, 130), 0.36)
    # 1. karede düşük güvenli parazit kutu hemen yayınlanmamalı
    r0 = tracker.update([ghost], frame_index=0)
    assert r0 == []
    # 2. karede aynı yerde tekrar görünürse onaylanıp Track #1 almalı
    r1 = tracker.update([Detection(BoundingBox(52, 52, 122, 132), 0.38)], frame_index=1)
    assert len(r1) == 1 and r1[0][0] == 1
