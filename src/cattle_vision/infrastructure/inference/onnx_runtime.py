"""ONNX Runtime oturum fabrikası — Unicode yol güvenliği ve donanım sağlayıcı seçimi."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort

from cattle_vision.domain.events import ModelLoadError


def available_providers() -> list[str]:
    try:
        return list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]


def resolve_providers(preference: str = "auto") -> list[str]:
    avail = set(available_providers())
    pref = preference.strip().lower()
    if pref == "cuda":
        ordered = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif pref == "dml":
        ordered = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif pref == "cpu":
        ordered = ["CPUExecutionProvider"]
    else:
        ordered = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
    selected = [p for p in ordered if p in avail]
    return selected or ["CPUExecutionProvider"]


def create_onnx_session(
    model_path: Path,
    provider_preference: str = "auto",
) -> tuple[ort.InferenceSession, str]:
    """ONNX modelini bayt olarak yükleyerek Türkçe/Unicode yol hatalarından kaçınır."""
    if not model_path.is_file():
        raise ModelLoadError(f"ONNX model dosyası bulunamadı: {model_path}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_threads = max(1, min(6, (os.cpu_count() or 4) // 2))
    options.intra_op_num_threads = cpu_threads
    options.inter_op_num_threads = 1

    providers = resolve_providers(provider_preference)
    try:
        model_bytes = model_path.read_bytes()
        session = ort.InferenceSession(model_bytes, sess_options=options, providers=providers)
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            try:
                session = ort.InferenceSession(
                    model_path.read_bytes(),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as fallback_exc:
                raise ModelLoadError(f"ONNX modeli yüklenemedi ({model_path.name}): {fallback_exc}") from fallback_exc
        else:
            raise ModelLoadError(f"ONNX modeli yüklenemedi ({model_path.name}): {exc}") from exc

    active = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    return session, active
