"""Pillow + OpenCV tabanlı, çakışma önleyici Türkçe UTF-8 görselleştirme motoru."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cattle_vision.domain.models import CowObservation, FrameAnalysis, PostureLabel

_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/seguisb.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _place_badge(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    badge_w: int,
    badge_h: int,
    frame_w: int,
    frame_h: int,
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Çakışmaları en aza indirecek şekilde rozet konumu seçer."""
    candidates = [
        (x1, y1 - badge_h - 4),                  # Kutu üstü sol
        (x1 + 3, y1 + 3),                        # Kutu içi sol üst
        (x2 - badge_w - 3, y1 + 3),              # Kutu içi sağ üst
        (x1 + 3, y2 - badge_h - 3),              # Kutu içi sol alt
        (x1, y2 + 4),                            # Kutu altı sol
        (x1 + 3, y1 + badge_h + 7),              # Kutu içi ikinci satır
    ]
    best_rect: tuple[int, int, int, int] | None = None
    best_overlap_count = 10**9

    for cx, cy in candidates:
        bx1 = max(2, min(cx, frame_w - badge_w - 2))
        by1 = max(2, min(cy, frame_h - badge_h - 2))
        rect = (bx1, by1, bx1 + badge_w, by1 + badge_h)
        overlaps = sum(1 for occ in occupied if _rects_overlap(rect, occ))
        if overlaps == 0:
            return rect
        if overlaps < best_overlap_count:
            best_overlap_count = overlaps
            best_rect = rect

    assert best_rect is not None
    return best_rect


class PillowFrameRenderer:
    """Türkçe karakterleri net çizen, yoğun ahırlarda rozet çakışmalarını önleyen çizici."""

    def render(
        self,
        frame: np.ndarray,
        analysis: FrameAnalysis,
        selected_track_id: int | None = None,
    ) -> np.ndarray:
        if not analysis.observations:
            return frame.copy()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        base = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        frame_h, frame_w = frame.shape[:2]
        dense = len(analysis.observations) > 8
        scale = max(0.70, min(1.75, max(frame_w, frame_h) / 920.0))
        font_size = max(11, min(22, int(round((12.0 if dense else 14.0) * scale))))
        line_width = max(2, int(round(2.4 * scale)))
        font = _load_font(font_size)

        occupied: list[tuple[int, int, int, int]] = []

        # Sağ üstte sade sürü özet şeridi (çoklu tespitlerde)
        if len(analysis.observations) >= 2:
            hud = (
                f"Sığır: {analysis.cow_count}  |  "
                f"Ayakta: {analysis.standing_count}  ·  "
                f"Yatıyor: {analysis.lying_count}"
            )
            if analysis.uncertain_count:
                hud += f"  ·  Belirsiz: {analysis.uncertain_count}"
            hb = draw.textbbox((0, 0), hud, font=font)
            hw, hh = hb[2] - hb[0] + 18, hb[3] - hb[1] + 10
            hx1 = max(8, frame_w - hw - 10)
            hy1 = 8
            hud_rect = (hx1, hy1, hx1 + hw, hy1 + hh)
            occupied.append(hud_rect)
            draw.rounded_rectangle(
                hud_rect,
                radius=6,
                fill=(15, 23, 32, 215),
                outline=(148, 163, 184, 150),
                width=1,
            )
            draw.text((hx1 + 9, hy1 + 5 - hb[1]), hud, font=font, fill=(241, 245, 249, 255))

        # Seçili ineği en son (en üstte) çizmek için sırala
        indexed: list[tuple[int, CowObservation, bool]] = []
        for idx, obs in enumerate(analysis.observations, start=1):
            is_sel = selected_track_id is not None and obs.track_id == selected_track_id
            indexed.append((idx, obs, is_sel))
        indexed.sort(key=lambda item: item[2])

        for idx, obs, is_selected in indexed:
            x1, y1, x2, y2 = obs.detection.bbox.to_int_tuple()
            color = obs.posture.label.color_rgb
            radius = max(4, int(5 * scale))

            # Seçili inek varsa diğerlerini hafifçe geri plana çek
            box_alpha = 250 if is_selected or selected_track_id is None else 175
            fill_alpha = 52 if is_selected else (18 if selected_track_id is None else 10)

            if is_selected:
                draw.rounded_rectangle(
                    [x1 - 2, y1 - 2, x2 + 2, y2 + 2],
                    radius=radius + 1,
                    outline=(255, 255, 255, 245),
                    width=line_width + 2,
                )

            draw.rounded_rectangle(
                [x1, y1, x2, y2],
                radius=radius,
                fill=(*color, fill_alpha),
                outline=(*color, box_alpha),
                width=line_width,
            )

            # Köşe vurguları
            corner = max(7, min(20, int(min(x2 - x1, y2 - y1) * 0.17)))
            accent_w = line_width + 1
            for cx, cy, dx, dy in (
                (x1, y1, corner, corner),
                (x2, y1, -corner, corner),
                (x1, y2, corner, -corner),
                (x2, y2, -corner, -corner),
            ):
                draw.line([(cx, cy), (cx + dx, cy)], fill=(*color, box_alpha), width=accent_w)
                draw.line([(cx, cy), (cx, cy + dy)], fill=(*color, box_alpha), width=accent_w)

            tag_id = f"#{obs.track_id}" if obs.track_id is not None else f"#{idx}"
            conf_pct = round(obs.posture.confidence * 100)
            if dense and not is_selected:
                short_lbl = {
                    PostureLabel.LYING: "Y",
                    PostureLabel.STANDING: "A",
                    PostureLabel.UNCERTAIN: "?",
                }[obs.posture.label]
                label_text = f"{tag_id} {short_lbl} %{conf_pct}"
            else:
                parts = [tag_id, obs.posture.label.display_name, f"%{conf_pct}"]
                if obs.behavior is not None:
                    parts.append(obs.behavior.label.display_name)
                label_text = " · ".join(parts)

            text_box = draw.textbbox((0, 0), label_text, font=font)
            tw = text_box[2] - text_box[0]
            th = text_box[3] - text_box[1]
            pad_x = max(6, int(7 * scale))
            pad_y = max(3, int(3.5 * scale))
            badge_w = tw + pad_x * 2 + 2
            badge_h = th + pad_y * 2

            bx1, by1, bx2, by2 = _place_badge(
                x1, y1, x2, y2, badge_w, badge_h, frame_w, frame_h, occupied
            )
            occupied.append((bx1, by1, bx2, by2))

            badge_bg_alpha = 235 if is_selected else 208
            draw.rounded_rectangle(
                [bx1, by1, bx2, by2],
                radius=max(4, int(4.5 * scale)),
                fill=(15, 23, 32, badge_bg_alpha),
                outline=(255, 255, 255, 240) if is_selected else (*color, 225),
                width=2 if is_selected else 1,
            )
            draw.rectangle([bx1 + 2, by1 + 3, bx1 + 5, by2 - 3], fill=(*color, 255))
            draw.text(
                (bx1 + pad_x + 2, by1 + pad_y - text_box[1]),
                label_text,
                font=font,
                fill=(248, 250, 252, 255),
            )

        composited = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.asarray(composited), cv2.COLOR_RGB2BGR)
