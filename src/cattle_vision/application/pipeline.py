"""Çekirdek analiz boru hattı (Detection + IoS -> Watch Zone -> Classification + not_cow Veto + Embedding -> ByteTrack Re-ID -> EMA + Histerezis -> Behavior)."""

from __future__ import annotations

import inspect
import time
from collections import defaultdict, deque
from typing import Any, Sequence

from cattle_vision.core.interfaces import (
    BehaviorAnalyzer,
    CowDetector,
    FrameArray,
    ObjectTracker,
    PostureClassifier,
)
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.models import (
    BoundingBox,
    CowObservation,
    Detection,
    FrameAnalysis,
    MediaAnalysisReport,
    PostureClassification,
    PostureLabel,
    TrackSummary,
)


class AnalysisPipeline:
    """Tüm görüntü işleme aşamalarını yalnızca soyut arayüzler üzerinden orkestre eder."""

    def __init__(
        self,
        detector: CowDetector,
        classifier: PostureClassifier,
        tracker: ObjectTracker | None = None,
        behavior_analyzer: BehaviorAnalyzer | None = None,
        config: PipelineConfig | None = None,
        model_version: str = "2.3.0",
    ) -> None:
        self._detector = detector
        self._classifier = classifier
        self._tracker = tracker
        self._behavior_analyzer = behavior_analyzer
        self._config = config or PipelineConfig()
        self._model_version = model_version
        self._ema_probs: dict[int, dict[PostureLabel, float]] = {}
        self._last_definitive: dict[int, PostureLabel] = {}
        self._crop_buffers: dict[int, deque[FrameArray]] = defaultdict(lambda: deque(maxlen=16))
        self._inspect_capabilities()

    def _inspect_capabilities(self) -> None:
        det_params = inspect.signature(self._detector.detect).parameters
        self._detector_accepts_margin = "confuser_margin" in det_params
        self._detector_accepts_ios = "nested_ios_threshold" in det_params
        self._tracker_accepts_embeddings = (
            self._tracker is not None
            and "embeddings" in inspect.signature(self._tracker.update).parameters
        )

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def detector_name(self) -> str:
        return self._detector.name

    @property
    def classifier_name(self) -> str:
        return self._classifier.name

    @property
    def active_provider(self) -> str:
        return str(getattr(self._detector, "active_provider", "CPUExecutionProvider"))

    def swap_models(
        self,
        detector: CowDetector,
        classifier: PostureClassifier,
        model_version: str | None = None,
    ) -> None:
        """Çalışma zamanında profil veya GPU/CPU sağlayıcısı değiştiğinde modelleri canlı yeniler."""
        self._detector = detector
        self._classifier = classifier
        if model_version:
            self._model_version = model_version
        self._inspect_capabilities()
        self.reset_temporal_state()

    def update_config(self, config: PipelineConfig) -> None:
        self._config = config
        if self._tracker is not None and hasattr(self._tracker, "configure"):
            params = inspect.signature(self._tracker.configure).parameters
            kwargs: dict[str, Any] = {}
            if "use_reid" in params:
                kwargs["use_reid"] = config.enable_reid_tracking
            if "min_hits" in params:
                kwargs["min_hits"] = config.tracker_min_hits
            self._tracker.configure(
                config.tracker_iou_threshold,
                config.tracker_max_missed,
                **kwargs,
            )

    def reset_temporal_state(self) -> None:
        if self._tracker is not None:
            self._tracker.reset()
        if self._behavior_analyzer is not None:
            self._behavior_analyzer.reset()
        self._ema_probs.clear()
        self._last_definitive.clear()
        self._crop_buffers.clear()

    def analyze_frame(
        self,
        frame: FrameArray,
        *,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        manual_rois: Sequence[BoundingBox] | None = None,
        watch_zone: BoundingBox | None = None,
        use_tracking: bool = False,
        source_fps: float = 5.0,
    ) -> FrameAnalysis:
        t0 = time.perf_counter()
        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])

        if manual_rois:
            detections = [
                Detection(
                    bbox=box.clamp(frame_w, frame_h),
                    confidence=1.0,
                    class_name="cow",
                    is_manual=True,
                )
                for box in manual_rois
                if box.clamp(frame_w, frame_h).width >= 8 and box.clamp(frame_w, frame_h).height >= 8
            ]
        else:
            det_kwargs: dict[str, Any] = {
                "confidence_threshold": self._config.detection_confidence,
            }
            if self._detector_accepts_margin:
                det_kwargs["confuser_margin"] = self._config.confuser_margin
            if self._detector_accepts_ios:
                det_kwargs["nested_ios_threshold"] = self._config.nested_ios_threshold
            detections = self._detector.detect(frame, **det_kwargs)

            # İsteğe bağlı İzleme Bölgesi (Watch Zone) filtresi — koridor/yol/insan alanlarını dışlamak için
            if watch_zone is not None and watch_zone.width >= 16 and watch_zone.height >= 16:
                detections = [
                    det for det in detections
                    if watch_zone.contains_point(*det.bbox.center)
                ]

        # Geçerli tespitler için kırpımları hazırla ve sınıflandır + (varsa) not_cow skoru ve Re-ID gömme vektörü al
        crops: list[FrameArray] = []
        valid_dets: list[Detection] = []
        for det in detections:
            expanded = det.bbox.expand(self._config.crop_margin, frame_w, frame_h)
            x1, y1, x2, y2 = expanded.to_int_tuple()
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crops.append(frame[y1:y2, x1:x2])
            valid_dets.append(det)

        classifications: list[PostureClassification] = []
        embeddings: list[Any] = []
        if crops:
            if hasattr(self._classifier, "classify_batch_with_embeddings"):
                classifications, embeddings = self._classifier.classify_batch_with_embeddings(
                    crops, review_threshold=self._config.review_threshold
                )
            else:
                classifications = self._classifier.classify_batch(
                    crops, review_threshold=self._config.review_threshold
                )
                embeddings = [None] * len(crops)

        # 2. Aşama Veto Kapısı: 3 sınıflı sınıflandırıcı (lying/standing/not_cow) sığır olmayanları eler
        veto_thresh = float(self._config.not_cow_threshold)
        kept_dets: list[Detection] = []
        kept_embs: list[Any] = []
        det_payload: dict[int, tuple[FrameArray, PostureClassification]] = {}
        for det, crop, posture, emb in zip(valid_dets, crops, classifications, embeddings):
            if not det.is_manual and veto_thresh > 0.0 and posture.not_cow_prob >= veto_thresh:
                continue
            kept_dets.append(det)
            kept_embs.append(emb)
            det_payload[id(det)] = (crop, posture)

        # ByteTrack + Re-ID + Tentative/Confirmed takibi
        if use_tracking and self._tracker is not None and self._config.enable_tracking:
            if self._tracker_accepts_embeddings and self._config.enable_reid_tracking:
                tracked: list[tuple[int | None, Detection]] = [
                    (tid, det)
                    for tid, det in self._tracker.update(kept_dets, frame_index, embeddings=kept_embs)
                ]
            else:
                tracked = [(tid, det) for tid, det in self._tracker.update(kept_dets, frame_index)]
        else:
            tracked = [(idx + 1, det) for idx, det in enumerate(kept_dets)]

        observations: list[CowObservation] = []
        for track_id, det in tracked:
            payload = det_payload.get(id(det))
            if payload is None:
                continue
            crop, posture = payload
            if use_tracking and track_id is not None:
                posture = self._smooth_posture(track_id, posture)

            behavior = None
            if (
                self._behavior_analyzer is not None
                and self._config.enable_behavior_module
                and track_id is not None
            ):
                buf = self._crop_buffers[track_id]
                buf.append(crop)
                behavior = self._behavior_analyzer.analyze_track(track_id, list(buf), source_fps)

            observations.append(
                CowObservation(
                    track_id=track_id,
                    detection=det,
                    posture=posture,
                    behavior=behavior,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            width=frame_w,
            height=frame_h,
            observations=observations,
            inference_ms=elapsed_ms,
        )

    def _smooth_posture(
        self,
        track_id: int,
        current: PostureClassification,
    ) -> PostureClassification:
        alpha = max(0.05, min(1.0, float(self._config.temporal_ema_alpha)))
        prev = self._ema_probs.get(track_id)
        if prev is None or alpha >= 0.999:
            smoothed = dict(current.probabilities)
        else:
            smoothed = {}
            for label, prob in current.probabilities.items():
                smoothed[label] = alpha * prob + (1.0 - alpha) * prev.get(label, prob)
            total = sum(smoothed.values())
            if total > 0:
                smoothed = {k: v / total for k, v in smoothed.items()}
        self._ema_probs[track_id] = smoothed

        raw_label = max(smoothed, key=smoothed.__getitem__)
        confidence = smoothed[raw_label]

        # Histerezis: Onaylı bir izde Yatıyor <-> Ayakta arası sınır titremesini önle
        hyst = max(0.0, min(0.25, float(self._config.posture_hysteresis)))
        prev_def = self._last_definitive.get(track_id)
        if prev_def is not None and raw_label != prev_def and hyst > 0.0:
            flip_required = max(self._config.review_threshold, 0.50 + hyst)
            if confidence < flip_required:
                raw_label = prev_def
                confidence = smoothed.get(prev_def, confidence)

        final_label = (
            raw_label
            if confidence >= self._config.review_threshold
            else PostureLabel.UNCERTAIN
        )
        if final_label in (PostureLabel.LYING, PostureLabel.STANDING):
            self._last_definitive[track_id] = final_label

        return PostureClassification(
            label=final_label,
            raw_label=raw_label,
            confidence=confidence,
            probabilities=smoothed,
            not_cow_prob=current.not_cow_prob,
        )


def reapply_review_threshold(report: MediaAnalysisReport, review_threshold: float) -> MediaAnalysisReport:
    """Mevcut rapordaki olasılıklara yeni güven eşiğini yeniden model çalıştırmadan (0 ms) uygular."""
    thresh = float(review_threshold)
    new_frames: list[FrameAnalysis] = []
    for frame in report.frames:
        new_obs: list[CowObservation] = []
        for obs in frame.observations:
            p = obs.posture
            new_lbl = p.raw_label if p.confidence >= thresh else PostureLabel.UNCERTAIN
            new_posture = PostureClassification(
                label=new_lbl,
                raw_label=p.raw_label,
                confidence=p.confidence,
                probabilities=dict(p.probabilities),
                not_cow_prob=p.not_cow_prob,
            )
            new_obs.append(
                CowObservation(
                    detection=obs.detection,
                    posture=new_posture,
                    track_id=obs.track_id,
                    behavior=obs.behavior,
                )
            )
        new_frames.append(
            FrameAnalysis(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                width=frame.width,
                height=frame.height,
                observations=new_obs,
                inference_ms=frame.inference_ms,
            )
        )
    return MediaAnalysisReport(
        source_path=report.source_path,
        media_kind=report.media_kind,
        width=report.width,
        height=report.height,
        fps=report.fps,
        total_frames=report.total_frames,
        analyzed_frames=report.analyzed_frames,
        duration_sec=report.duration_sec,
        frames=new_frames,
        track_summaries=build_track_summaries(new_frames),
        model_version=report.model_version,
        annotated_output_path=report.annotated_output_path,
        created_at=report.created_at,
    )


def build_track_summaries(frames: Sequence[FrameAnalysis]) -> list[TrackSummary]:
    """Kare dizisindeki tüm gözlemlerden her takip kimliği için özet istatistik üretir."""
    grouped: dict[int, list[tuple[float, CowObservation]]] = defaultdict(list)
    for frame in frames:
        for obs in frame.observations:
            if obs.track_id is not None:
                grouped[obs.track_id].append((frame.timestamp_sec, obs))

    summaries: list[TrackSummary] = []
    for track_id in sorted(grouped):
        entries = grouped[track_id]
        timestamps = [ts for ts, _ in entries]
        lying = sum(1 for _, obs in entries if obs.posture.label == PostureLabel.LYING)
        standing = sum(1 for _, obs in entries if obs.posture.label == PostureLabel.STANDING)
        uncertain = sum(1 for _, obs in entries if obs.posture.label == PostureLabel.UNCERTAIN)
        mean_conf = sum(obs.posture.confidence for _, obs in entries) / len(entries)

        transitions = 0
        last_definitive: PostureLabel | None = None
        for _, obs in entries:
            lbl = obs.posture.label
            if lbl in (PostureLabel.LYING, PostureLabel.STANDING):
                if last_definitive is not None and lbl != last_definitive:
                    transitions += 1
                last_definitive = lbl

        if lying == 0 and standing == 0:
            dominant = PostureLabel.UNCERTAIN
        elif lying >= standing:
            dominant = PostureLabel.LYING
        else:
            dominant = PostureLabel.STANDING

        summaries.append(
            TrackSummary(
                track_id=track_id,
                first_seen_sec=min(timestamps),
                last_seen_sec=max(timestamps),
                total_frames=len(entries),
                lying_frames=lying,
                standing_frames=standing,
                uncertain_frames=uncertain,
                dominant_posture=dominant,
                mean_confidence=mean_conf,
                transitions=transitions,
            )
        )
    return summaries
