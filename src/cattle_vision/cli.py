"""CattleVision komut satırı arayüzü (fotoğraf, video ve toplu analiz)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cattle_vision.application.factory import create_analysis_service
from cattle_vision.domain.config import PipelineConfig
from cattle_vision.domain.events import CattleVisionError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cattle-vision-cli",
        description="Sığır duruş analizi komut satırı aracı (otomatik tespit + sınıflandırma + takip).",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Model manifest JSON yolu.")
    parser.add_argument("--profile", choices=("accurate", "fast"), default="accurate", help="Duruş sınıflandırıcı profili.")
    parser.add_argument("--conf", type=float, default=None, help="Sığır tespit güven eşiği (0-1).")
    parser.add_argument("--review", type=float, default=None, help="Belirsiz duruş güven eşiği (0-1).")
    parser.add_argument("--device", choices=("auto", "cuda", "dml", "cpu"), default="auto")

    sub = parser.add_subparsers(dest="command", required=True)

    img = sub.add_parser("image", help="Tek bir fotoğrafı analiz et.")
    img.add_argument("input", type=Path, help="Girdi fotoğraf yolu.")
    img.add_argument("--output", "-o", type=Path, default=None, help="İşaretli PNG çıktı yolu.")
    img.add_argument("--report", "-r", type=Path, default=None, help="JSON/CSV rapor çıktı yolu.")

    vid = sub.add_parser("video", help="Bir videoyu analiz et ve takip raporu oluştur.")
    vid.add_argument("input", type=Path, help="Girdi video yolu.")
    vid.add_argument("--output", "-o", type=Path, default=None, help="İşaretli MP4 çıktı yolu.")
    vid.add_argument("--report", "-r", type=Path, default=None, help="JSON/CSV rapor çıktı yolu.")
    vid.add_argument("--sample-fps", type=float, default=5.0, help="Saniyede analiz edilecek kare sayısı.")

    batch = sub.add_parser("batch", help="Bir klasördeki tüm fotoğraf/videoları analiz et.")
    batch.add_argument("input_dir", type=Path, help="Medya dosyalarının bulunduğu klasör.")
    batch.add_argument("--output-dir", "-o", type=Path, default=None, help="İşaretli çıktı klasörü.")
    batch.add_argument("--csv", type=Path, default=None, help="Toplu özet CSV yolu.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        init_cfg = PipelineConfig(
            model_profile=args.profile,
            execution_provider=args.device,
        )
        service, manifest = create_analysis_service(args.manifest, config=init_cfg)
        cfg = PipelineConfig(**service.config.to_dict())
        if args.conf is not None:
            cfg.detection_confidence = args.conf
        if args.review is not None:
            cfg.review_threshold = args.review
        if getattr(args, "sample_fps", None) is not None:
            cfg.video_sample_fps = args.sample_fps
        service.update_config(cfg)

        if args.command == "image":
            report, _, _ = service.analyze_image(args.input, output_image_path=args.output)
            frame = report.frames[0]
            print(
                f"[{manifest.version}] {args.input.name}: {frame.cow_count} sığır tespit edildi "
                f"(Yatıyor: {frame.lying_count}, Ayakta: {frame.standing_count}, "
                f"Belirsiz: {frame.uncertain_count}) · {frame.inference_ms:.1f} ms"
            )
            if args.report:
                fmt = "csv" if args.report.suffix.lower() == ".csv" else "json"
                service.export_report(report, args.report, format_name=fmt)
                print(f"Rapor kaydedildi: {args.report}")
        elif args.command == "video":
            report = service.analyze_video(
                args.input,
                output_video_path=args.output,
                on_progress=lambda p: print(f"\r{p.message} ({p.percent:5.1f}%)", end="", flush=True),
            )
            print()
            print(
                f"[{manifest.version}] {args.input.name}: {report.analyzed_frames} kare analiz edildi · "
                f"En yüksek: {report.peak_cow_count} sığır · "
                f"Yatıyor: %{report.lying_ratio * 100:.1f} · "
                f"Ayakta: %{report.standing_ratio * 100:.1f} · "
                f"Takip edilen sığır: {len(report.track_summaries)}"
            )
            if args.report:
                fmt = "csv" if args.report.suffix.lower() == ".csv" else "json"
                service.export_report(report, args.report, format_name=fmt)
                print(f"Rapor kaydedildi: {args.report}")
        elif args.command == "batch":
            files = sorted(args.input_dir.iterdir())
            reports = service.analyze_batch(
                files,
                output_dir=args.output_dir,
                on_progress=lambda p: print(f"{p.message}", flush=True),
            )
            print(f"Toplam {len(reports)} dosya işlendi.")
            if args.csv:
                service.export_batch_csv(reports, args.csv)
                print(f"Toplu özet CSV kaydedildi: {args.csv}")
        return 0
    except (CattleVisionError, OSError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
