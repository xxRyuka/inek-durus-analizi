"""ONNX tabanlı kalibre sığır duruş sınıflandırıcısı (2 veya 3 sınıflı [lying, standing, not_cow] + Re-ID embedding)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from cattle_vision.domain.config import ClassifierSpec
from cattle_vision.domain.models import PostureClassification, PostureLabel
from cattle_vision.infrastructure.inference.onnx_runtime import create_onnx_session


class OnnxPostureClassifier:
    """Fine-tune edilmiş ConvNeXt/EfficientNet ONNX modeliyle duruş + not_cow veto + Re-ID gömme çıkarımı."""

    def __init__(
        self,
        model_path: Path,
        spec: ClassifierSpec,
        provider_preference: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self._spec = spec
        self._batch_size = max(1, batch_size)
        self._session, self._provider = create_onnx_session(model_path, provider_preference)
        self._input_name = self._session.get_inputs()[0].name
        outputs = [o.name for o in self._session.get_outputs()]
        self._logits_name = outputs[0]
        self._embedding_name = "embedding" if "embedding" in outputs else (outputs[1] if len(outputs) > 1 else None)
        self._mean = np.asarray(spec.mean, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(spec.std, dtype=np.float32).reshape(3, 1, 1)
        self._pad_bgr = tuple(int(round(v * 255)) for v in reversed(spec.mean))

        # 2 sınıflı (lying, standing) ve 3 sınıflı (lying, standing, not_cow) modelleri geriye dönük uyumlu çöz
        self._raw_classes = [item.strip().lower() for item in spec.class_order]
        self._posture_indices: list[tuple[int, PostureLabel]] = []
        self._not_cow_index: int | None = None
        for idx, cname in enumerate(self._raw_classes):
            if cname == "not_cow":
                self._not_cow_index = idx
            else:
                self._posture_indices.append((idx, PostureLabel(cname)))

    @property
    def name(self) -> str:
        return f"{self._spec.architecture} ({self._provider})"

    @property
    def active_provider(self) -> str:
        return self._provider

    @property
    def supports_embeddings(self) -> bool:
        return self._embedding_name is not None

    @property
    def supports_not_cow_veto(self) -> bool:
        return self._not_cow_index is not None

    def _preprocess_one(self, crop: np.ndarray) -> np.ndarray:
        side = self._spec.input_size
        h, w = crop.shape[:2]
        scale = side / max(h, w)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

        left = (side - new_w) // 2
        right = side - new_w - left
        top = (side - new_h) // 2
        bottom = side - new_h - top
        square = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=self._pad_bgr,
        )
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        return (chw - self._mean) / self._std

    @staticmethod
    def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
        scaled = logits / max(1e-4, float(temperature))
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def classify_batch_with_embeddings(
        self,
        crops: Sequence[np.ndarray],
        review_threshold: float | None = None,
    ) -> tuple[list[PostureClassification], list[np.ndarray | None]]:
        if not crops:
            return [], []

        threshold = (
            self._spec.default_review_threshold
            if review_threshold is None
            else float(review_threshold)
        )
        results: list[PostureClassification] = []
        embeddings: list[np.ndarray | None] = []
        out_names = [self._logits_name] + ([self._embedding_name] if self._embedding_name else [])

        for start in range(0, len(crops), self._batch_size):
            chunk = crops[start : start + self._batch_size]
            batch = np.stack([self._preprocess_one(img) for img in chunk], axis=0).astype(np.float32)
            outputs = self._session.run(out_names, {self._input_name: batch})
            logits = np.asarray(outputs[0], dtype=np.float32)
            emb_batch = np.asarray(outputs[1], dtype=np.float32) if len(outputs) > 1 else None
            probs_batch = self._softmax(logits, self._spec.temperature)

            for idx, probs in enumerate(probs_batch):
                not_cow_prob = (
                    float(probs[self._not_cow_index])
                    if self._not_cow_index is not None and self._not_cow_index < len(probs)
                    else 0.0
                )
                raw_posture_sum = sum(float(probs[ci]) for ci, _ in self._posture_indices)
                denom = max(1e-6, raw_posture_sum)
                prob_map = {
                    label: float(probs[ci]) / denom
                    for ci, label in self._posture_indices
                }
                raw_label = max(prob_map, key=prob_map.__getitem__)
                confidence = float(prob_map[raw_label])
                final_label = raw_label if confidence >= threshold else PostureLabel.UNCERTAIN
                results.append(
                    PostureClassification(
                        label=final_label,
                        raw_label=raw_label,
                        confidence=confidence,
                        probabilities=prob_map,
                        not_cow_prob=not_cow_prob,
                    )
                )
                if emb_batch is not None:
                    vec = emb_batch[idx].reshape(-1)
                    norm = float(np.linalg.norm(vec))
                    embeddings.append((vec / max(1e-8, norm)).astype(np.float32))
                else:
                    embeddings.append(None)
        return results, embeddings

    def classify_batch(
        self,
        crops: Sequence[np.ndarray],
        review_threshold: float | None = None,
    ) -> list[PostureClassification]:
        results, _ = self.classify_batch_with_embeddings(crops, review_threshold=review_threshold)
        return results
