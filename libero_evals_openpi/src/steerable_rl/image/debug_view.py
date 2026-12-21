"""Live debug window with three labeled camera panels."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_LABEL_BAR_HEIGHT = 44
PANEL_LABEL_FONT_SIZE = 22
TASK_LINE_GAP = 6
TASK_BAR_PADDING_Y = 8


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    if hasattr(draw, "textbbox"):
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    return draw.textsize(text, font=font)  # type: ignore[attr-defined]


def _truncate_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> str:
    if _text_size(draw, text, font)[0] <= max_width:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = text[:mid] + ell
        if _text_size(draw, candidate, font)[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell if lo > 0 else ell


def _split_task_two_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> tuple[str, str]:
    """Wrap task description into two lines that fit ``max_width``."""
    text = " ".join(text.split())
    if not text:
        return "", ""

    words = text.split()
    if len(words) == 1:
        word = words[0]
        if _text_size(draw, word, font)[0] <= max_width:
            return word, ""
        return _truncate_to_width(draw, word, font, max_width), ""

    best_split = len(words) // 2
    best_balance = float("inf")
    found = False
    for i in range(1, len(words)):
        line1 = " ".join(words[:i])
        line2 = " ".join(words[i:])
        if _text_size(draw, line1, font)[0] > max_width or _text_size(draw, line2, font)[0] > max_width:
            continue
        found = True
        balance = abs(i - len(words) / 2)
        if balance < best_balance:
            best_balance = balance
            best_split = i

    if found:
        return " ".join(words[:best_split]), " ".join(words[best_split:])

    mid = len(words) // 2
    line1 = _truncate_to_width(draw, " ".join(words[:mid]), font, max_width)
    line2 = _truncate_to_width(draw, " ".join(words[mid:]), font, max_width)
    return line1, line2


def _task_bar_height(font: ImageFont.ImageFont) -> int:
    probe = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(probe)
    _, line_h = _text_size(draw, "Ay", font)
    return TASK_BAR_PADDING_Y * 2 + line_h * 2 + TASK_LINE_GAP


def _labeled_panel(
    arr: np.ndarray,
    label: str,
    font: ImageFont.ImageFont,
) -> Image.Image:
    """Stack a label bar above the image so labels do not occlude pixels."""
    panel = np.asarray(arr, dtype=np.uint8)
    if panel.ndim == 2:
        panel = np.stack([panel] * 3, axis=-1)
    img = Image.fromarray(panel)
    label_bar = Image.new("RGB", (img.width, PANEL_LABEL_BAR_HEIGHT), (0, 0, 0))
    label_draw = ImageDraw.Draw(label_bar)
    label_draw.text((8, 8), label, fill=(255, 255, 255), font=font)

    combined = Image.new("RGB", (img.width, PANEL_LABEL_BAR_HEIGHT + img.height))
    combined.paste(label_bar, (0, 0))
    combined.paste(img, (0, PANEL_LABEL_BAR_HEIGHT))
    return combined


def make_triptych(
    policy_third_person: np.ndarray,
    policy_wrist: np.ndarray,
    vlm_third_person: np.ndarray,
    labels: tuple[str, str, str] = (
        "Policy third-person",
        "Policy wrist",
        "VLM third-person",
    ),
    task_name: str | None = None,
) -> np.ndarray:
    """Concatenate three RGB images horizontally with per-panel and optional task labels."""
    panel_font = _load_font(PANEL_LABEL_FONT_SIZE)
    panels = [
        _labeled_panel(arr, label, panel_font)
        for arr, label in zip(
            (policy_third_person, policy_wrist, vlm_third_person), labels, strict=True
        )
    ]
    row = Image.fromarray(np.concatenate([np.array(p) for p in panels], axis=1))

    if not task_name:
        return np.array(row)

    task_font = panel_font
    max_text_width = row.width - 16
    banner_draw_probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    line1, line2 = _split_task_two_lines(banner_draw_probe, task_name, task_font, max_text_width)
    task_bar_height = _task_bar_height(task_font)

    banner = Image.new("RGB", (row.width, task_bar_height), (0, 0, 0))
    banner_draw = ImageDraw.Draw(banner)
    _, line_h = _text_size(banner_draw, "Ay", task_font)
    y = TASK_BAR_PADDING_Y
    for line in (line1, line2):
        if not line:
            continue
        tw, _ = _text_size(banner_draw, line, task_font)
        tx = max(0, (row.width - tw) // 2)
        banner_draw.text((tx, y), line, fill=(255, 255, 255), font=task_font)
        y += line_h + TASK_LINE_GAP

    combined = Image.new("RGB", (row.width, task_bar_height + row.height))
    combined.paste(banner, (0, 0))
    combined.paste(row, (0, task_bar_height))
    return np.array(combined)


INFO_BAR_FONT_SIZE = 18
INFO_BAR_PADDING_Y = 8
INFO_LINE_GAP = 4


def format_vlm_parsed_action_lines(vlm_output: dict) -> list[str]:
    """Human-readable lines for the VLM steering footer bar."""
    fine = bool(vlm_output.get("fine", False))
    coords = np.asarray(vlm_output.get("coords", []), dtype=np.float64).round(3).tolist()
    lines = [f"fine={fine}  coords={coords}"]
    if "motion_amount" in vlm_output:
        lines.append(f"motion_amount={vlm_output['motion_amount']!r}")
    reasoning = vlm_output.get("reasoning")
    if reasoning:
        text = " ".join(str(reasoning).split())
        if len(text) > 160:
            text = text[:157] + "..."
        lines.append(f"reasoning: {text}")
    return lines


def overlay_vlm_command_arrow(
    image_rgb: np.ndarray,
    vlm_output: dict,
    *,
    origin_uv: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw the VLM ``coords`` command as an arrow on the query image.

    Image-axis mapping matches the andy_* prompts:
      x: farther (-1) → up in image / closer (+1) → down in image
      y: left (-1) → left / right (+1) → right
      z: world down/up shown as a text glyph (not an in-plane arrow)
    """
    img = np.asarray(image_rgb, dtype=np.uint8).copy()
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    h, w = int(img.shape[0]), int(img.shape[1])
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = _load_font(max(14, min(h, w) // 14))

    if origin_uv is None:
        ox, oy = w * 0.5, h * 0.45
    else:
        ox = float(np.clip(origin_uv[0], 0, w - 1))
        oy = float(np.clip(origin_uv[1], 0, h - 1))

    fine = bool(vlm_output.get("fine", False))
    coords = np.asarray(vlm_output.get("coords", [0, 0, 0]), dtype=np.float64).reshape(-1)
    if coords.size < 3:
        coords = np.pad(coords, (0, 3 - coords.size))
    cx, cy, cz = float(coords[0]), float(coords[1]), float(coords[2])

    # Origin marker (gripper).
    r0 = max(3, min(h, w) // 40)
    draw.ellipse((ox - r0, oy - r0, ox + r0, oy + r0), outline=(255, 220, 0), width=2)

    if fine or (abs(cx) < 1e-6 and abs(cy) < 1e-6 and abs(cz) < 1e-6):
        draw.ellipse(
            (ox - 2 * r0, oy - 2 * r0, ox + 2 * r0, oy + 2 * r0),
            outline=(0, 220, 80),
            width=3,
        )
        draw.text((ox + 6, oy - 18), "FINE", fill=(0, 220, 80), font=font)
        return np.array(pil)

    amount = str(vlm_output.get("motion_amount", "more")).lower()
    scale = 0.55 if amount == "less" else 1.0
    length = scale * 0.28 * min(h, w)

    # Prompt axes → image pixel deltas (u right, v down).
    du = cy * length
    dv = cx * length
    ex = float(np.clip(ox + du, 0, w - 1))
    ey = float(np.clip(oy + dv, 0, h - 1))

    color = (255, 64, 64)
    width = max(3, min(h, w) // 64)
    draw.line((ox, oy, ex, ey), fill=color, width=width)

    # Arrowhead.
    vec = np.array([ex - ox, ey - oy], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-3:
        unit = vec / norm
        left = np.array([-unit[1], unit[0]])
        tip = np.array([ex, ey])
        ah = max(8.0, 0.28 * norm)
        p1 = tip - unit * ah + left * ah * 0.55
        p2 = tip - unit * ah - left * ah * 0.55
        draw.polygon(
            [(ex, ey), (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))],
            fill=color,
        )

    z_label = ""
    if cz > 0:
        z_label = "z:+up"
    elif cz < 0:
        z_label = "z:-down"
    label = f"[{int(cx)},{int(cy)},{int(cz)}]"
    if z_label:
        label = f"{label} {z_label}"
    if amount:
        label = f"{label} ({amount})"
    tx = float(np.clip(ex + 6, 0, w - 1))
    ty = float(np.clip(ey - 18, 0, h - 20))
    draw.text((tx, ty), label, fill=(255, 255, 255), font=font)
    return np.array(pil)


def _info_bar_height(font: ImageFont.ImageFont, num_lines: int) -> int:
    probe = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(probe)
    _, line_h = _text_size(draw, "Ay", font)
    return INFO_BAR_PADDING_Y * 2 + num_lines * line_h + max(0, num_lines - 1) * INFO_LINE_GAP


def _append_info_bar(
    image_rgb: np.ndarray,
    lines: list[str],
    *,
    title: str = "VLM parsed action",
) -> np.ndarray:
    if not lines:
        return image_rgb

    font = _load_font(INFO_BAR_FONT_SIZE)
    title_font = _load_font(PANEL_LABEL_FONT_SIZE)
    body_lines = [title, *lines]
    bar_h = _info_bar_height(font, len(body_lines))
    bar = Image.new("RGB", (image_rgb.shape[1], bar_h), (24, 24, 24))
    draw = ImageDraw.Draw(bar)
    _, line_h = _text_size(draw, "Ay", font)
    y = INFO_BAR_PADDING_Y
    for i, line in enumerate(body_lines):
        use_font = title_font if i == 0 else font
        draw.text((8, y), line, fill=(255, 255, 255), font=use_font)
        _, lh = _text_size(draw, line, use_font)
        y += lh + INFO_LINE_GAP

    base = Image.fromarray(image_rgb)
    combined = Image.new("RGB", (base.width, base.height + bar_h))
    combined.paste(base, (0, 0))
    combined.paste(bar, (0, base.height))
    return np.array(combined)


def resize_rgb_to_match(reference: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Resize ``image`` to ``reference`` spatial resolution (H, W)."""
    ref = np.asarray(reference, dtype=np.uint8)
    img = np.asarray(image, dtype=np.uint8)
    if ref.shape[:2] == img.shape[:2]:
        return img
    pil = Image.fromarray(img)
    pil = pil.resize((ref.shape[1], ref.shape[0]), Image.BILINEAR)
    return np.array(pil)


def make_vlm_steering_triptych(
    policy_third_person: np.ndarray,
    policy_wrist: np.ndarray,
    vlm_query_image: np.ndarray,
    vlm_output: dict,
    *,
    task_name: str | None = None,
    step_lines: list[str] | None = None,
    gripper_pixel: tuple[float, float] | None = None,
) -> np.ndarray:
    """Triptych for VLM steering: policy cameras + annotated image sent to the VLM."""
    vlm_panel = resize_rgb_to_match(policy_third_person, vlm_query_image)
    # Scale gripper pixel if the VLM panel was resized to match policy resolution.
    origin = gripper_pixel
    src = np.asarray(vlm_query_image)
    if origin is not None and src.ndim >= 2 and src.shape[:2] != vlm_panel.shape[:2]:
        sy = vlm_panel.shape[0] / max(src.shape[0], 1)
        sx = vlm_panel.shape[1] / max(src.shape[1], 1)
        origin = (float(origin[0]) * sx, float(origin[1]) * sy)
    vlm_panel = overlay_vlm_command_arrow(vlm_panel, vlm_output, origin_uv=origin)
    frame = make_triptych(
        policy_third_person,
        policy_wrist,
        vlm_panel,
        labels=("Policy third-person", "Policy wrist", "VLM query + command"),
        task_name=task_name,
    )
    footer_lines = format_vlm_parsed_action_lines(vlm_output)
    if step_lines:
        footer_lines.extend(step_lines)
    return _append_info_bar(frame, footer_lines)


class DebugViewSink:
    """Optional OpenCV window for non-headless eval (needs ``DISPLAY`` / Xserv)."""

    def __init__(self, window_name: str = "libero_eval_debug"):
        self._window_name = window_name
        self._cv2 = None
        self._enabled = False

    def setup(self) -> bool:
        display = os.environ.get("DISPLAY", "")
        try:
            import cv2

            self._cv2 = cv2
            self._cv2.namedWindow(self._window_name, self._cv2.WINDOW_NORMAL)
            # Force a first waitKey so X11/Xserv actually maps the window.
            self._cv2.waitKey(1)
            self._enabled = True
            print(
                f"[debug view] OpenCV window {self._window_name!r} "
                f"(DISPLAY={display or '(unset)'}). "
                "Set DISPLAY=:0 (or your Xserv display) if the window is blank.",
                flush=True,
            )
            return True
        except Exception as exc:
            self._enabled = False
            print(
                f"[debug view] Could not open OpenCV window ({exc}). "
                f"DISPLAY={display or '(unset)'}. "
                "For Xserv: export DISPLAY=:0 and ensure X11 forwarding / local X server.",
                flush=True,
            )
            return False

    def show(self, rgb: np.ndarray, *, wait_ms: int = 1) -> None:
        if not self._enabled or self._cv2 is None:
            return
        bgr = rgb[:, :, ::-1] if rgb.shape[-1] == 3 else rgb
        self._cv2.imshow(self._window_name, bgr)
        self._cv2.waitKey(max(int(wait_ms), 1))

    def close(self) -> None:
        if self._enabled and self._cv2 is not None:
            self._cv2.destroyWindow(self._window_name)
