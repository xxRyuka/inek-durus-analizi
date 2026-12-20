"""YOLO ONNX tabanlı sığır dedektörü (karıştırıcı sınıf marj kontrollü CowDetector uygulaması)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cattle_vision.domain.config import DetectorSpec
from cattle_vision.domain.models import BoundingBox, Detection
from cattle_vision.infrastructure.inference.onnx_runtime import create_onnx_session


class YoloOnnxDetector:
    """Ultralytics YOLO (v8/v11) ONNX çıkışını çözen, karıştırıcı hayvan eleme destekli dedektör."""

    def __init__(
        self,
        model_path: Path,
        spec: DetectorSpec,
        provider_preference: str = "auto",
    ) -> None:
        self._spec = spec
        self._session, self._provider = create_onnx_session(model_path, provider_preference)
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self._cow_ids = set(spec.cow_class_ids)

    @property
    def name(self) -> str:
        return f"{self._spec.architecture} ({self._provider})"

    @property
    def active_provider(self) -> str:
        return self._provider

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        size = self._spec.input_size
        h, w = frame.shape[:2]
        scale = min(size / w, size / h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

        pad_x = (size - new_w) / 2.0
        pad_y = (size - new_h) / 2.0
        left = int(round(pad_x - 0.1))
        right = int(round(pad_x + 0.1))
        top = int(round(pad_y - 0.1))
        bottom = int(round(pad_y + 0.1))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        if padded.shape[0] != size or padded.shape[1] != size:
            padded = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
        return padded, scale, (float(left), float(top))

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float | None = None,
        confuser_margin: float | None = None,
        nested_ios_threshold: float | None = None,
    ) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        conf_thresh = (
            self._spec.default_confidence
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        margin = (
            self._spec.confuser_margin
            if confuser_margin is None
            else float(confuser_margin)
        )
        ios_thresh = (
            self._spec.nested_ios_threshold
            if nested_ios_threshold is None
            else float(nested_ios_threshold)
        )
        orig_h, orig_w = frame.shape[:2]
        padded, scale, (pad_x, pad_y) = self._letterbox(frame)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        blob = blob[None, ...]

        raw_out = self._session.run([self._output_name], {self._input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim != 2:
            return []

        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T

        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        valid_ids = [cid for cid in sorted(self._cow_ids) if cid < class_scores.shape[1]]
        if not valid_ids:
            return []

        top_classes = np.argmax(class_scores, axis=1).astype(np.int32)
        top_scores = class_scores[np.arange(len(class_scores)), top_classes]
        is_cow = np.isin(top_classes, valid_ids)

        # Çok sınıflı dedektörde (cow vs other_animal), karıştırıcı sınıfa karşı marj kontrolü
        other_ids = [c for c in range(class_scores.shape[1]) if c not in self._cow_ids]
        if other_ids and margin > 0:
            best_other = np.max(class_scores[:, other_ids], axis=1)
            margin_ok = (top_scores - best_other) >= margin
        else:
            margin_ok = np.ones(len(top_scores), dtype=bool)

        keep = is_cow & margin_ok & (top_scores >= conf_thresh)
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        scores = top_scores[keep].astype(np.float32)
        classes = top_classes[keep]

        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0.0, float(orig_h))

        widths = x2 - x1
        heights = y2 - y1
        size_ok = (widths >= 10.0) & (heights >= 10.0)
        if not np.any(size_ok):
            return []

        x1, y1, x2, y2 = x1[size_ok], y1[size_ok], x2[size_ok], y2[size_ok]
        scores = scores[size_ok]
        classes = classes[size_ok]

        nms_boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores.tolist(),
            score_threshold=conf_thresh,
            nms_threshold=self._spec.nms_iou,
        )
        if len(indices) == 0:
            return []

        flat_indices = np.asarray(indices).reshape(-1).tolist()
        detections: list[Detection] = []
        for idx in flat_indices:
            bbox = BoundingBox(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx]))
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=float(scores[idx]),
                    class_name="cow",
                    metadata={"detector_class_id": int(classes[idx])},
                )
            )

        detections.sort(key=lambda det: (-det.confidence, det.bbox.x1))
        if 0.0 < ios_thresh < 1.0 and len(detections) > 1:
            detections = self._suppress_nested_duplicates(detections, ios_thresh)
        return detections

    @staticmethod
    def _suppress_nested_duplicates(detections: list[Detection], ios_threshold: float) -> list[Detection]:
        """İki aşamalı geometrik filtre:
        1) Birleşik Grup Kutusu Reddi: Büyük bir kutunun içinde 2+ birbirinden ayrı sığır kutusu
           varsa (toplam alan >= %35), güveni daha yüksek olsa bile dev grup kutusunu siler ve
           bireysel inekleri korur.
        2) Tek Sığır Parça Bastırma (IoS): Kalan kutularda tek bir sığırın içinde oluşan küçük
           baş/gövde parçalarını bastırır.
        """
        if len(detections) <= 1:
            return detections

        # Aşama 1: 2+ ayrı ineği tek kutuda birleştiren dev kapsayıcı kutuları tespit et ve ele
        composite_drop: set[int] = set()
        for i, outer in enumerate(detections):
            outer_area = outer.bbox.area
            if outer_area <= 0.0:
                continue
            inners = [
                det
                for j, det in enumerate(detections)
                if j != i
                and det.bbox.area <= outer_area * 0.78
                and det.bbox.ios(outer.bbox) >= 0.72
            ]
            if len(inners) < 2:
                continue

            # İç kutular arasından birbirinden gerçekten ayrı bireyleri seç
            distinct: list[Detection] = []
            for cand in sorted(inners, key=lambda d: -d.confidence):
                if all(
                    cand.bbox.iou(sel.bbox) < 0.45 and cand.bbox.ios(sel.bbox) < 0.75
                    for sel in distinct
                ):
                    distinct.append(cand)

            if len(distinct) >= 2:
                covered = sum(d.bbox.area for d in distinct)
                if covered >= outer_area * 0.35:
                    composite_drop.add(i)

        remaining = [det for i, det in enumerate(detections) if i not in composite_drop]

        # Aşama 2: Tek sığır üzerinde oluşan iç içe/kısmi çift kutuları (IoS tabanlı) bastır
        kept: list[Detection] = []
        for cand in remaining:
            suppressed = False
            for existing in kept:
                ios = cand.bbox.ios(existing.bbox)
                if ios < ios_threshold:
                    continue
                # (a) Daha düşük güvenli aday, daha güçlü kutunun neredeyse tamamen içindeyse (baş/gövde parçası)
                if cand.bbox.area <= existing.bbox.area * 1.15:
                    suppressed = True
                    break
                # (b) Aday daha büyükse ama güveni çok daha düşükse ve ciddi örtüşüyorsa
                if ios >= max(ios_threshold, 0.85) and cand.confidence < existing.confidence - 0.12 and cand.bbox.iou(existing.bbox) >= 0.30:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(cand)
        return kept
