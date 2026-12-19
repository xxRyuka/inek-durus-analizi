"""Eğitimde hiç görülmemiş bağımsız test setlerinde (HAMK test, 97 fotoğraf, 24 klip, gerçek negatifler) tam doğrulama."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from cattle_vision.application.factory import create_analysis_service, default_config_for_manifest
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.models import BoundingBox, PostureLabel
from cattle_vision.infrastructure.media.video_io import VideoReader, read_image_bgr


def _metrics(y_true: list[int], y_pred: list[int]) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    lying_rec = cm[0][0] / max(1, cm[0][0] + cm[0][1])
    stand_rec = cm[1][1] / max(1, cm[1][0] + cm[1][1])
    return {
        "samples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "lying_recall": round(lying_rec, 4),
        "standing_recall": round(stand_rec, 4),
        "confusion_matrix": cm,
    }


def _label_to_int(label: PostureLabel) -> int:
    return 0 if label == PostureLabel.LYING else 1


def evaluate_all(root: Path) -> dict:
    service, manifest = create_analysis_service(root / "models" / "manifest.json")
    pipeline = service.pipeline

    report: dict = {
        "model_version": manifest.version,
        "active_provider": service.active_execution_provider(),
    }

    # 0. Hız testi (15 inekli ahır karesi — Accurate vs Fast profil)
    barn_sample = root / "test_medya" / "02_ahir_coklu_inek" / "ahir_test_01.jpg"
    if barn_sample.is_file():
        b_img = read_image_bgr(barn_sample)
        # Warm-up
        pipeline.analyze_frame(b_img, use_tracking=False)
        acc_times = [pipeline.analyze_frame(b_img, use_tracking=False).inference_ms for _ in range(5)]
        report["speed_benchmark_15cow_barn"] = {
            "provider": service.active_execution_provider(),
            "accurate_ms": round(float(np.median(acc_times)), 1),
            "accurate_fps": round(1000.0 / max(1.0, float(np.median(acc_times))), 1),
        }

    # 1. HAMK bağımsız test seti (BarnCam-01-02 ve BarnCam-01-11 — 142 kare, 1402 inek kutusu)
    prepared = json.loads((root / "data" / "prepared_v2" / "prepared_manifest.json").read_text(encoding="utf-8"))
    hamk_test_frames = [r for r in prepared["hamk_frames"] if r["split"] == "test"]
    hamk_true, hamk_pred_gtbox, hamk_auto_matched_true, hamk_auto_matched_pred = [], [], [], []
    hamk_gt_total = 0
    hamk_detected_recall_hits = 0

    for rec in hamk_test_frames:
        img = read_image_bgr(Path(rec["image_path"]))
        h, w = img.shape[:2]
        gt_boxes = [BoundingBox(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in rec["boxes_norm"]]
        gt_classes = rec["classes"]
        hamk_gt_total += len(gt_boxes)

        res_gt = pipeline.analyze_frame(img, manual_rois=gt_boxes, use_tracking=False)
        for cls_id, obs in zip(gt_classes, res_gt.observations):
            hamk_true.append(cls_id)
            hamk_pred_gtbox.append(_label_to_int(obs.posture.raw_label))

        res_auto = pipeline.analyze_frame(img, use_tracking=False)
        for gt_box, cls_id in zip(gt_boxes, gt_classes):
            best_iou = 0.0
            best_obs = None
            for obs in res_auto.observations:
                iou = gt_box.iou(obs.detection.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_obs = obs
            if best_iou >= 0.45 and best_obs is not None:
                hamk_detected_recall_hits += 1
                hamk_auto_matched_true.append(cls_id)
                hamk_auto_matched_pred.append(_label_to_int(best_obs.posture.raw_label))

    report["hamk_test_gt_boxes"] = _metrics(hamk_true, hamk_pred_gtbox)
    report["hamk_test_auto_end_to_end"] = {
        "gt_cows": hamk_gt_total,
        "detection_recall_iou45": round(hamk_detected_recall_hits / max(1, hamk_gt_total), 4),
        **_metrics(hamk_auto_matched_true, hamk_auto_matched_pred),
    }

    # 2. Bağımsız 97 Wikimedia fotoğrafı (evaluation/fresh.json)
    fresh = json.loads((root / "evaluation" / "fresh.json").read_text(encoding="utf-8"))["samples"]
    ph_true, ph_gt_forced, ph_gt_uncertain = [], [], 0
    ph_auto_true, ph_auto_forced, ph_auto_detected = [], [], 0
    t0 = time.perf_counter()
    for item in fresh:
        img = read_image_bgr(root / "evaluation" / "photos" / f"{item['id']}.jpg")
        h, w = img.shape[:2]
        x1, y1, x2, y2 = item["roi"]
        gt_box = BoundingBox(x1 * w, y1 * h, x2 * w, y2 * h)

        res_gt = pipeline.analyze_frame(img, manual_rois=[gt_box], use_tracking=False)
        obs = res_gt.observations[0]
        ph_true.append(int(item["class_id"]))
        ph_gt_forced.append(_label_to_int(obs.posture.raw_label))
        if obs.posture.label == PostureLabel.UNCERTAIN:
            ph_gt_uncertain += 1

        res_auto = pipeline.analyze_frame(img, use_tracking=False)
        if res_auto.observations:
            best_obs = max(res_auto.observations, key=lambda o: gt_box.iou(o.detection.bbox))
            if gt_box.iou(best_obs.detection.bbox) >= 0.25:
                ph_auto_detected += 1
                ph_auto_true.append(int(item["class_id"]))
                ph_auto_forced.append(_label_to_int(best_obs.posture.raw_label))

    photo_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(fresh))
    report["fresh_97_photos_gt_box"] = {
        **_metrics(ph_true, ph_gt_forced),
        "uncertain_count": ph_gt_uncertain,
    }
    report["fresh_97_photos_auto"] = {
        "target_cow_detected": ph_auto_detected,
        "detection_rate": round(ph_auto_detected / max(1, len(fresh)), 4),
        "avg_ms_per_photo_both_modes": round(photo_ms, 1),
        **_metrics(ph_auto_true, ph_auto_forced),
    }

    # 3. Bağımsız 24 CattleBehaviours6 test klibi (evaluation/clips.json)
    clips = json.loads((root / "evaluation" / "clips.json").read_text(encoding="utf-8"))["samples"]
    cl_true, cl_auto_pred, cl_auto_detected_clips = [], [], 0
    cl_full_true, cl_full_pred = [], []
    for item in clips:
        clip_path = root / "evaluation" / "clips" / f"{item['id']}.mp4"
        expected = int(item["class_id"])

        vid_report = service.analyze_video(clip_path)
        lying_votes = sum(
            1 for fr in vid_report.frames for o in fr.observations if o.posture.raw_label == PostureLabel.LYING
        )
        stand_votes = sum(
            1 for fr in vid_report.frames for o in fr.observations if o.posture.raw_label == PostureLabel.STANDING
        )
        if lying_votes + stand_votes > 0:
            cl_auto_detected_clips += 1
            cl_true.append(expected)
            cl_auto_pred.append(0 if lying_votes >= stand_votes else 1)

        with VideoReader(clip_path) as reader:
            meta = reader.metadata
            full_box = BoundingBox(0, 0, meta.width, meta.height)
        vid_full = service.analyze_video(clip_path, manual_rois=[full_box])
        ly = sum(1 for fr in vid_full.frames for o in fr.observations if o.posture.raw_label == PostureLabel.LYING)
        st = sum(1 for fr in vid_full.frames for o in fr.observations if o.posture.raw_label == PostureLabel.STANDING)
        cl_full_true.append(expected)
        cl_full_pred.append(0 if ly >= st else 1)

    report["clips_24_auto"] = {
        "detected_clips": cl_auto_detected_clips,
        "detection_rate": round(cl_auto_detected_clips / max(1, len(clips)), 4),
        **_metrics(cl_true, cl_auto_pred),
    }
    report["clips_24_full_frame"] = _metrics(cl_full_true, cl_full_pred)

    # 4. Negatif / İnek olmayan görseller (sentetik + gerçek at/koyun/boş mera test_medya/04_negatif_test_ineksiz)
    rng = np.random.default_rng(123)
    negatives = [
        ("black", np.zeros((480, 640, 3), dtype=np.uint8)),
        ("white", np.full((480, 640, 3), 255, dtype=np.uint8)),
        ("noise", rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)),
        ("green_field", np.full((480, 640, 3), (40, 140, 50), dtype=np.uint8)),
    ]
    neg_fp = sum(pipeline.analyze_frame(img, use_tracking=False).cow_count for _n, img in negatives)
    report["negative_non_cow_test"] = {
        "tested_images": len(negatives),
        "false_positive_cows": neg_fp,
        "passed": neg_fp == 0,
    }

    real_neg_dir = root / "test_medya" / "04_negatif_test_ineksiz"
    if real_neg_dir.is_dir():
        real_negs = sorted(real_neg_dir.glob("*.jpg"))
        fp_files = []
        for p in real_negs:
            res = pipeline.analyze_frame(read_image_bgr(p), use_tracking=False)
            if res.cow_count > 0:
                fp_files.append({"file": p.name, "cows": res.cow_count})
        report["real_negative_sheep_horse_barn_test"] = {
            "tested_images": len(real_negs),
            "clean_zero_fp": len(real_negs) - len(fp_files),
            "false_positive_files": fp_files,
        }

    # 5. Fast Profil (EfficientNet-B0) hız + bağımsız doğruluk özeti
    if "fast" in manifest.available_profiles():
        fast_base = default_config_for_manifest(manifest)
        fast_spec = manifest.resolve_classifier_spec("fast")
        fast_cfg = PipelineConfig(**{
            **fast_base.to_dict(),
            "review_threshold": fast_spec.default_review_threshold,
            "not_cow_threshold": fast_spec.not_cow_threshold,
            "crop_margin": fast_spec.crop_margin,
            "model_profile": "fast",
        })
        fast_service, _ = create_analysis_service(root / "models" / "manifest.json", config=fast_cfg)
        fast_pipe = fast_service.pipeline

        if barn_sample.is_file():
            b_img = read_image_bgr(barn_sample)
            fast_pipe.analyze_frame(b_img, use_tracking=False)
            f_times = [fast_pipe.analyze_frame(b_img, use_tracking=False).inference_ms for _ in range(5)]
            report.setdefault("speed_benchmark_15cow_barn", {}).update(
                {
                    "fast_ms": round(float(np.median(f_times)), 1),
                    "fast_fps": round(1000.0 / max(1.0, float(np.median(f_times))), 1),
                }
            )

        f_hamk_t, f_hamk_p = [], []
        for rec in hamk_test_frames:
            img = read_image_bgr(Path(rec["image_path"]))
            h, w = img.shape[:2]
            gt_boxes = [BoundingBox(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in rec["boxes_norm"]]
            res_gt = fast_pipe.analyze_frame(img, manual_rois=gt_boxes, use_tracking=False)
            for cls_id, obs in zip(rec["classes"], res_gt.observations):
                f_hamk_t.append(cls_id)
                f_hamk_p.append(_label_to_int(obs.posture.raw_label))

        f_ph_t, f_ph_p = [], []
        for item in fresh:
            img = read_image_bgr(root / "evaluation" / "photos" / f"{item['id']}.jpg")
            h, w = img.shape[:2]
            x1, y1, x2, y2 = item["roi"]
            res_gt = fast_pipe.analyze_frame(
                img, manual_rois=[BoundingBox(x1 * w, y1 * h, x2 * w, y2 * h)], use_tracking=False
            )
            f_ph_t.append(int(item["class_id"]))
            f_ph_p.append(_label_to_int(res_gt.observations[0].posture.raw_label))

        f_cl_t, f_cl_p = [], []
        for item in clips:
            clip_path = root / "evaluation" / "clips" / f"{item['id']}.mp4"
            vr = fast_service.analyze_video(clip_path)
            ly = sum(1 for fr in vr.frames for o in fr.observations if o.posture.raw_label == PostureLabel.LYING)
            st = sum(1 for fr in vr.frames for o in fr.observations if o.posture.raw_label == PostureLabel.STANDING)
            if ly + st > 0:
                f_cl_t.append(int(item["class_id"]))
                f_cl_p.append(0 if ly >= st else 1)

        report["fast_profile_benchmark"] = {
            "hamk_test_gt_boxes": _metrics(f_hamk_t, f_hamk_p),
            "fresh_97_photos_gt_box": _metrics(f_ph_t, f_ph_p),
            "clips_24_auto": _metrics(f_cl_t, f_cl_p),
        }

    out_path = root / "evaluation" / "benchmark_v2.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_path = root / "models" / "manifest.json"
    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_data.setdefault("metrics", {})["independent_benchmark"] = report
    manifest_path.write_text(json.dumps(m_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    evaluate_all(Path(__file__).resolve().parents[1])
