"""Mevcut eğitilmiş ONNX sınıflandırıcısının son sınıflandırma katmanı öncesi gömme (embedding) çıktısını ekler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference


def expose_embedding_output(onnx_path: Path) -> int:
    model = onnx.load(str(onnx_path))
    output_names = [o.name for o in model.graph.output]
    if "embedding" in output_names:
        print(f"{onnx_path.name} zaten 'embedding' çıktısına sahip.", flush=True)
        for o in model.graph.output:
            if o.name == "embedding":
                dim = o.type.tensor_type.shape.dim[-1].dim_value
                return int(dim or 0)

    # Son Gemm/MatMul düğümünün girdi tensörünü bul (sınıflandırıcı başlığından hemen önceki özellik vektörü)
    logits_name = model.graph.output[0].name
    head_node = None
    for node in reversed(model.graph.node):
        if logits_name in node.output and node.op_type in ("Gemm", "MatMul"):
            head_node = node
            break
    if head_node is None:
        for node in reversed(model.graph.node):
            if node.op_type in ("Gemm", "MatMul"):
                head_node = node
                break
    if head_node is None:
        raise RuntimeError(f"Sınıflandırıcı başlık düğümü bulunamadı: {onnx_path}")

    feat_tensor = head_node.input[0]
    inferred = shape_inference.infer_shapes(model)
    emb_dim = 0
    for vi in inferred.graph.value_info:
        if vi.name == feat_tensor:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims:
                emb_dim = int(dims[-1])
            break

    # Identity düğümü ile temiz 'embedding' adıyla ikinci çıktı ekle
    id_node = helper.make_node("Identity", inputs=[feat_tensor], outputs=["embedding"], name="ExposeEmbedding")
    model.graph.node.append(id_node)
    emb_out = helper.make_tensor_value_info(
        "embedding",
        TensorProto.FLOAT,
        ["batch", emb_dim if emb_dim > 0 else "feat"],
    )
    model.graph.output.append(emb_out)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))

    # ONNX Runtime ile doğrula
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path.read_bytes(), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: np.zeros((2, 3, 224, 224), dtype=np.float32)})
    print(
        f"Çift çıktı doğrulandı ({onnx_path.name}): logits={outs[0].shape}, embedding={outs[1].shape}",
        flush=True,
    )
    return int(outs[1].shape[-1])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    expose_embedding_output(root / "models" / "posture_classifier.onnx")
