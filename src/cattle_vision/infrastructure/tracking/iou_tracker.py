"""Hafif, hız tahminli IoU + merkez mesafesi tabanlı çoklu nesne takipçisi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cattle_vision.domain.models import BoundingBox, Detection


@dataclass
class _TrackSlot:
    track_id: int
    bbox: BoundingBox
    vx: float = 0.0
    vy: float = 0.0
    last_frame: int = 0
    missed: int = 0

    def predicted_box(self) -> BoundingBox:
        return BoundingBox(
            self.bbox.x1 + self.vx,
            self.bbox.y1 + self.vy,
            self.bbox.x2 + self.vx,
            self.bbox.y2 + self.vy,
        )


class IouObjectTracker:
    """Video kareleri arasında her ineğe kararlı kimlik (track_id) atar."""

    def __init__(self, iou_threshold: float = 0.28, max_missed: int = 12) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_missed = max(1, int(max_missed))
        self._next_id = 1
        self._tracks: dict[int, _TrackSlot] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def configure(self, iou_threshold: float, max_missed: int) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_missed = max(1, int(max_missed))

    def update(self, detections: Sequence[Detection], frame_index: int) -> list[tuple[int, Detection]]:
        if not detections:
            self._age_unmatched(set())
            return []

        if not self._tracks:
            assigned: list[tuple[int, Detection]] = []
            for det in detections:
                tid = self._allocate(det.bbox, frame_index)
                assigned.append((tid, det))
            return assigned

        # Tüm (track, detection) çiftleri için IoU tabanlı eşleşme skorlarını hesapla
        candidates: list[tuple[float, int, int]] = []
        for tid, slot in self._tracks.items():
            pred = slot.predicted_box()
            for det_idx, det in enumerate(detections):
                score = pred.iou(det.bbox)
                if score >= self._iou_threshold:
                    candidates.append((score, tid, det_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        det_to_track: dict[int, int] = {}

        for _score, tid, det_idx in candidates:
            if tid in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(det_idx)
            det_to_track[det_idx] = tid
            slot = self._tracks[tid]
            old_cx, old_cy = slot.bbox.center
            new_cx, new_cy = detections[det_idx].bbox.center
            # Yumuşatılmış hız tahmini
            slot.vx = 0.6 * slot.vx + 0.4 * (new_cx - old_cx)
            slot.vy = 0.6 * slot.vy + 0.4 * (new_cy - old_cy)
            slot.bbox = detections[det_idx].bbox
            slot.last_frame = frame_index
            slot.missed = 0

        # Eşleşmeyen tespitlere yeni kimlik ata
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_dets:
                tid = self._allocate(det.bbox, frame_index)
                det_to_track[det_idx] = tid
                matched_tracks.add(tid)

        self._age_unmatched(matched_tracks)

        return [(det_to_track[idx], det) for idx, det in enumerate(detections)]

    def _allocate(self, bbox: BoundingBox, frame_index: int) -> int:
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = _TrackSlot(track_id=tid, bbox=bbox, last_frame=frame_index)
        return tid

    def _age_unmatched(self, matched_tracks: set[int]) -> None:
        expired: list[int] = []
        for tid, slot in self._tracks.items():
            if tid not in matched_tracks:
                slot.missed += 1
                slot.vx *= 0.7
                slot.vy *= 0.7
                if slot.missed > self._max_missed:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]
