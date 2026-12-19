"""CattleVision uygulaması için çoklu çözünürlüklü .ico ve .png ikon üretici."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"


def render_icon(size: int = 512) -> Image.Image:
    """Koyu lacivert yuvarlatılmış rozet içinde zümrüt kamera çerçevesi ve stilize sığır silüeti."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(size * 0.05)
    radius = int(size * 0.22)

    # Arka plan gölge + koyu rozet
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(15, 23, 42, 255),
        outline=(16, 185, 129, 255),
        width=max(4, int(size * 0.032)),
    )

    # İç ince vurgu çerçevesi
    inner = int(size * 0.115)
    draw.rounded_rectangle(
        [inner, inner, size - inner, size - inner],
        radius=int(radius * 0.72),
        fill=(21, 32, 51, 255),
        outline=(38, 53, 77, 255),
        width=max(2, int(size * 0.012)),
    )

    # 4 köşe bilgisayarlı görü nişangahı (reticle brackets)
    b_in = int(size * 0.19)
    b_len = int(size * 0.11)
    bw = max(4, int(size * 0.026))
    emerald = (52, 211, 153, 255)
    corners = [
        ((b_in, b_in + b_len), (b_in, b_in), (b_in + b_len, b_in)),
        ((size - b_in - b_len, b_in), (size - b_in, b_in), (size - b_in, b_in + b_len)),
        ((b_in, size - b_in - b_len), (b_in, size - b_in), (b_in + b_len, size - b_in)),
        ((size - b_in - b_len, size - b_in), (size - b_in, size - b_in), (size - b_in, size - b_in - b_len)),
    ]
    for pts in corners:
        draw.line(pts, fill=emerald, width=bw, joint="curve")

    # Stilize sığır silüeti (temiz geometrik yan profil — küçük boyutta bile okunaklı)
    cow_color = (241, 245, 249, 255)
    accent_blue = (59, 130, 246, 255)

    def p(x: float, y: float) -> tuple[int, int]:
        return (int(round(x * size)), int(round(y * size)))

    # Gövde
    draw.rounded_rectangle(
        [p(0.28, 0.42)[0], p(0.28, 0.42)[1], p(0.69, 0.62)[0], p(0.62, 0.62)[1]],
        radius=int(size * 0.055),
        fill=cow_color,
    )
    # Boyun ve kafa
    neck_head = [
        p(0.62, 0.43),
        p(0.73, 0.34),
        p(0.81, 0.37),
        p(0.82, 0.44),
        p(0.76, 0.48),
        p(0.67, 0.56),
    ]
    draw.polygon(neck_head, fill=cow_color)
    # Kulak / küçük boynuz vurgusu
    draw.polygon([p(0.72, 0.34), p(0.70, 0.28), p(0.75, 0.32)], fill=emerald)
    # Bacaklar (4 temiz bacak)
    leg_w = int(size * 0.048)
    for lx in (0.31, 0.39, 0.56, 0.63):
        x0 = int(lx * size)
        draw.rounded_rectangle(
            [x0, int(0.58 * size), x0 + leg_w, int(0.75 * size)],
            radius=int(size * 0.018),
            fill=cow_color,
        )
    # Kuyruk
    draw.line([p(0.29, 0.46), p(0.23, 0.55), p(0.24, 0.63)], fill=cow_color, width=max(3, int(size * 0.022)))

    # Gövde üzerinde modern duruş/analiz noktası (mavi + zümrüt ikiz nokta)
    r_dot = int(size * 0.028)
    cx, cy = p(0.49, 0.52)
    draw.ellipse([cx - r_dot * 2, cy - r_dot, cx, cy + r_dot], fill=accent_blue)
    draw.ellipse([cx + int(size * 0.015), cy - r_dot, cx + int(size * 0.015) + r_dot * 2, cy + r_dot], fill=emerald)

    return img


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_icon(512)
    png_path = ASSETS_DIR / "cattle_vision.png"
    ico_path = ASSETS_DIR / "cattle_vision.ico"

    master.resize((256, 256), Image.Resampling.LANCZOS).save(png_path, format="PNG")
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Ikonlar olusturuldu: {png_path} ve {ico_path}")


if __name__ == "__main__":
    main()
