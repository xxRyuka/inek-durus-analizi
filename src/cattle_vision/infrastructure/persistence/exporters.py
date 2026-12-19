"""JSON ve CSV analiz raporu dışa aktarıcıları (ReportExporter uygulamaları)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from cattle_vision.domain.models import MediaAnalysisReport


class JsonReportExporter:
    @property
    def format_name(self) -> str:
        return "json"

    @property
    def file_extension(self) -> str:
        return ".json"

    def export(self, report: MediaAnalysisReport, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return output_path


class CsvReportExporter:
    """Excel ile uyumlu UTF-8 BOM'lu gözlem / kare tablosu dışa aktarıcısı."""

    @property
    def format_name(self) -> str:
        return "csv"

    @property
    def file_extension(self) -> str:
        return ".csv"

    def export(self, report: MediaAnalysisReport, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(
                [
                    "Kare",
                    "Zaman (sn)",
                    "Takip ID",
                    "Duruş",
                    "Güven (%)",
                    "Yatıyor Olasılığı",
                    "Ayakta Olasılığı",
                    "Tespit Güveni",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "Davranış",
                ]
            )
            for frame in report.frames:
                for obs in frame.observations:
                    b = obs.detection.bbox
                    writer.writerow(
                        [
                            frame.frame_index,
                            f"{frame.timestamp_sec:.2f}",
                            obs.track_id if obs.track_id is not None else "",
                            obs.posture.label.display_name,
                            f"{obs.posture.confidence * 100:.1f}",
                            f"{obs.posture.lying_prob:.4f}",
                            f"{obs.posture.standing_prob:.4f}",
                            f"{obs.detection.confidence:.4f}",
                            round(b.x1),
                            round(b.y1),
                            round(b.x2),
                            round(b.y2),
                            obs.behavior.label.display_name if obs.behavior else "",
                        ]
                    )
        return output_path


def export_batch_summary_csv(reports: Sequence[MediaAnalysisReport], output_path: Path) -> Path:
    """Toplu analiz özetini tek bir CSV tablosu olarak dışa aktarır."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(
            [
                "Dosya",
                "Tür",
                "Çözünürlük",
                "Analiz Edilen Kare",
                "En Yüksek Sığır Sayısı",
                "Yatıyor Gözlem",
                "Ayakta Gözlem",
                "Belirsiz Gözlem",
                "Yatıyor Oranı (%)",
                "Ayakta Oranı (%)",
                "Benzersiz Takip",
            ]
        )
        for report in reports:
            writer.writerow(
                [
                    Path(report.source_path).name,
                    report.media_kind.value,
                    f"{report.width}x{report.height}",
                    report.analyzed_frames,
                    report.peak_cow_count,
                    report.total_lying_observations,
                    report.total_standing_observations,
                    report.total_uncertain_observations,
                    f"{report.lying_ratio * 100:.1f}",
                    f"{report.standing_ratio * 100:.1f}",
                    len(report.track_summaries),
                ]
            )
    return output_path
