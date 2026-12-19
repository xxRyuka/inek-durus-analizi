"""ByteTrack (2 aşamalı) + Görsel Re-ID + Tentative/Confirmed hayalet iz eleme destekli çoklu sığır takipçisi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cattle_vision.domain.models import BoundingBox, Detection


@dataclass
class _ReIdTrack:
    track_id: int
    bbox: BoundingBox
    vx: float = 0.0
    vy: float = 0.0
    vw: float = 0.0
    vh: float = 0.0
    embedding: np.ndarray | None = None
    last_frame: int = 0
    missed: int = 0
    hits: int = 1
    confirmed: bool = False

    def predicted_box(self) -> BoundingBox:
        # Uzun süre kayıp kalan kutuların ekran dışına taşmasını engelleyen sönümlü 4B kestirim
        decay = 0.85 ** self.missed
        cx, cy = self.bbox.center
        ncx = cx + self.vx * decay
        ncy = cy + self.vy * decay
        nw = max(10.0, self.bbox.width + self.vw * decay * 0.5)
        nh = max(10.0, self.bbox.height + self.vh * decay * 0.5)
        return BoundingBox(ncx - nw * 0.5, ncy - nh * 0.5, ncx + nw * 0.5, ncy + nh * 0.5)

    def update_appearance(self, emb: np.ndarray | None) -> None:
        if emb is None:
            return
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            return
        unit = (emb / norm).astype(np.float32)
        if self.embedding is None:
            self.embedding = unit
        else:
            blended = 0.78 * self.embedding + 0.22 * unit
            b_norm = float(np.linalg.norm(blended))
            self.embedding = (blended / max(1e-8, b_norm)).astype(np.float32)


class ByteReIdTracker:
    """2 aşamalı ByteTrack + Re-ID + geçici (tentative) hayalet iz kapılı yüksek kararlılıklı takipçi."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed: int = 16,
        high_conf_threshold: float = 0.42,
        reid_weight: float = 0.35,
        use_reid: bool = True,
        min_hits: int = 2,
        instant_confirm_conf: float = 0.62,
    ) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_missed = max(1, int(max_missed))
        self._high_conf = float(high_conf_threshold)
        self._reid_weight = float(reid_weight)
        self._use_reid = bool(use_reid)
        self._min_hits = max(1, int(min_hits))
        self._instant_confirm_conf = float(instant_confirm_conf)
        self._next_id = 1
        self._next_temp_id = -1
        self._tracks: dict[int, _ReIdTrack] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._next_temp_id = -1
        self._tracks.clear()

    def configure(
        self,
        iou_threshold: float,
        max_missed: int,
        use_reid: bool | None = None,
        min_hits: int | None = None,
    ) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_missed = max(1, int(max_missed))
        if use_reid is not None:
            self._use_reid = bool(use_reid)
        if min_hits is not None:
            self._min_hits = max(1, int(min_hits))

    def update(
        self,
        detections: Sequence[Detection],
        frame_index: int,
        embeddings: Sequence[np.ndarray | None] | None = None,
    ) -> list[tuple[int, Detection]]:
        if not detections:
            self._age_unmatched(set())
            return []

        emb_list: list[np.ndarray | None] = (
            list(embeddings) if embeddings is not None else [None] * len(detections)
        )

        if not self._tracks:
            assigned: list[tuple[int, Detection]] = []
            for det, emb in zip(detections, emb_list):
                slot = self._allocate(det, frame_index, emb)
                if slot.confirmed:
                    assigned.append((slot.track_id, det))
            return assigned

        # ByteTrack: Tespitleri yüksek ve düşük güvenli olarak ikiye ayır
        high_indices = [i for i, d in enumerate(detections) if d.confidence >= self._high_conf]
        low_indices = [i for i, d in enumerate(detections) if d.confidence < self._high_conf]

        matched_keys: set[int] = set()
        det_to_key: dict[int, int] = {}

        # Aşama 1: Önce onaylı izleri, ardından geçici (tentative) izleri yüksek güvenli tespitlerle eşleştir
        confirmed_keys = [k for k, s in self._tracks.items() if s.confirmed]
        tentative_keys = [k for k, s in self._tracks.items() if not s.confirmed]

        self._associate_stage(
            det_indices=high_indices,
            track_keys=confirmed_keys,
            detections=detections,
            embeddings=emb_list,
            matched_keys=matched_keys,
            det_to_key=det_to_key,
            frame_index=frame_index,
            min_iou=self._iou_threshold,
            allow_reid_rescue=True,
        )

        unmatched_high = [i for i in high_indices if i not in det_to_key]
        if unmatched_high and tentative_keys:
            self._associate_stage(
                det_indices=unmatched_high,
                track_keys=tentative_keys,
                detections=detections,
                embeddings=emb_list,
                matched_keys=matched_keys,
                det_to_key=det_to_key,
                frame_index=frame_index,
                min_iou=max(0.20, self._iou_threshold),
                allow_reid_rescue=False,
            )

        # Aşama 2: Düşük güvenli (kısmen kapalı) tespitleri yalnızca kalan aktif izlerle (missed <= 2) eşleştir
        remaining_active = [
            k for k, slot in self._tracks.items()
            if k not in matched_keys and slot.missed <= 2
        ]
        if low_indices and remaining_active:
            self._associate_stage(
                det_indices=low_indices,
                track_keys=remaining_active,
                detections=detections,
                embeddings=emb_list,
                matched_keys=matched_keys,
                det_to_key=det_to_key,
                frame_index=frame_index,
                min_iou=max(0.18, self._iou_threshold - 0.06),
                allow_reid_rescue=False,
            )

        # Eşleşmeyen tespitlere yeni iz aç (yüksek güvenliyse anında onaylı, değilse geçici)
        for det_idx, det in enumerate(detections):
            if det_idx not in det_to_key:
                slot = self._allocate(det, frame_index, emb_list[det_idx])
                det_to_key[det_idx] = slot.track_id
                matched_keys.add(slot.track_id)

        self._age_unmatched(matched_keys)

        # Yalnızca onaylı izleri yayınla — tek karelik parazit tespitler kalıcı ID üretmez!
        output: list[tuple[int, Detection]] = []
        for idx, det in enumerate(detections):
            key = det_to_key[idx]
            slot = self._tracks.get(key)
            if slot is not None and slot.confirmed:
                output.append((slot.track_id, det))
        return output

    def _associate_stage(
        self,
        det_indices: list[int],
        track_keys: list[int],
        detections: Sequence[Detection],
        embeddings: Sequence[np.ndarray | None],
        matched_keys: set[int],
        det_to_key: dict[int, int],
        frame_index: int,
        min_iou: float,
        allow_reid_rescue: bool,
    ) -> None:
        if not det_indices or not track_keys:
            return

        candidates: list[tuple[float, int, int]] = []
        for key in track_keys:
            if key in matched_keys:
                continue
            slot = self._tracks[key]
            pred = slot.predicted_box()
            pred_cx, pred_cy = pred.center
            ref_size = max(pred.width, pred.height, 40.0)

            for det_idx in det_indices:
                if det_idx in det_to_key:
                    continue
                det = detections[det_idx]
                iou = pred.iou(det.bbox)

                reid_sim: float | None = None
                emb = embeddings[det_idx]
                if self._use_reid and slot.embedding is not None and emb is not None:
                    e_norm = float(np.linalg.norm(emb))
                    if e_norm > 1e-8:
                        reid_sim = float(np.dot(slot.embedding, emb / e_norm))

                if iou >= min_iou:
                    if reid_sim is not None:
                        sim01 = max(0.0, min(1.0, (reid_sim + 1.0) * 0.5))
                        score = (1.0 - self._reid_weight) * iou + self._reid_weight * sim01
                    else:
                        score = iou
                    candidates.append((score, key, det_idx))
                elif allow_reid_rescue and reid_sim is not None and reid_sim >= 0.84 and slot.missed >= 1:
                    dcx, dcy = det.bbox.center
                    dist = ((dcx - pred_cx) ** 2 + (dcy - pred_cy) ** 2) ** 0.5
                    if dist <= ref_size * 1.45:
                        candidates.append((0.20 + 0.5 * reid_sim, key, det_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _score, key, det_idx in candidates:
            if key in matched_keys or det_idx in det_to_key:
                continue
            slot = self._tracks[key]
            det = detections[det_idx]
            old_cx, old_cy = slot.bbox.center
            new_cx, new_cy = det.bbox.center
            slot.vx = 0.65 * slot.vx + 0.35 * (new_cx - old_cx)
            slot.vy = 0.65 * slot.vy + 0.35 * (new_cy - old_cy)
            slot.vw = 0.70 * slot.vw + 0.30 * (det.bbox.width - slot.bbox.width)
            slot.vh = 0.70 * slot.vh + 0.30 * (det.bbox.height - slot.bbox.height)
            slot.bbox = det.bbox
            slot.last_frame = frame_index
            slot.missed = 0
            slot.hits += 1
            slot.update_appearance(embeddings[det_idx])

            # Geçici iz yeterli onaya ulaştıysa gerçek pozitif Track ID ata
            final_key = key
            if not slot.confirmed and (
                slot.hits >= self._min_hits or det.confidence >= self._instant_confirm_conf or det.is_manual
            ):
                del self._tracks[key]
                real_id = self._next_id
                self._next_id += 1
                slot.track_id = real_id
                slot.confirmed = True
                self._tracks[real_id] = slot
                final_key = real_id

            matched_keys.add(final_key)
            det_to_key[det_idx] = final_key

    def _allocate(self, det: Detection, frame_index: int, emb: np.ndarray | None) -> _ReIdTrack:
        instant = self._min_hits <= 1 or det.is_manual or det.confidence >= self._instant_confirm_conf
        if instant:
            tid = self._next_id
            self._next_id += 1
        else:
            tid = self._next_temp_id
            self._next_temp_id -= 1
        slot = _ReIdTrack(
            track_id=tid,
            bbox=det.bbox,
            last_frame=frame_index,
            confirmed=instant,
        )
        slot.update_appearance(emb)
        self._tracks[tid] = slot
        return slot

    def _age_unmatched(self, matched_keys: set[int]) -> None:
        expired: list[int] = []
        for key, slot in self._tracks.items():
            if key not in matched_keys:
                slot.missed += 1
                slot.vx *= 0.7
                slot.vy *= 0.7
                slot.vw *= 0.6
                slot.vh *= 0.6
                # Geçici izler 2 kare içinde tekrar görünmezse hemen temizle
                limit = self._max_missed if slot.confirmed else 2
                if slot.missed > limit:
                    expired.append(key)
        for key in expired:
            del self._tracks[key]
