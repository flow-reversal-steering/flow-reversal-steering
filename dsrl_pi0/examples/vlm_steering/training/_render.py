"""GIF / W&B video / live preview rendering for VLM-steered trajectories.

Self-contained copy of the post-hoc visualization helpers that used to live in
``examples.train_utils_sim_variable_vlm_steering`` (``_draw_vlm_overlay_frame``,
``build_vlm_traj_visual_gif_and_frames``, ``_vlm_traj_wandb_avg_fps``), plus a small
:func:`log_vlm_traj_to_wandb` wrapper used by ``run_steering_stage``.

The video plays VLM-steered frames at ``fps_vlm`` (default 2 fps) and the rest at
``fps_rest`` (default 20 fps). For W&B we log a single MP4-style ``wandb.Video`` whose
constant framerate is chosen so the total playback length matches the variable-duration
GIF (W&B doesn't expose per-frame durations).

The :class:`LivePreview` class provides interactive per-step rendering during VLM
steering rollouts, mirroring the cv2-or-PNG fallback used by
``vlm_steering.scripts.displayed_steering_libero``: an OpenCV X11 window if HighGUI is
available, otherwise a rolling PNG written to ``<output_dir>/<png_filename>`` each step.
"""
from __future__ import annotations

import io
import os
import textwrap
from typing import Optional, Tuple

import numpy as np
import wandb


__all__ = [
    "LivePreview",
    "build_vlm_traj_visual_gif_and_frames",
    "log_vlm_traj_to_wandb",
]


def _draw_vlm_overlay_frame(
    frame: np.ndarray,
    instruction: str,
    *,
    max_width_chars: int = 48,
    font_size: int = 16,
    margin: int = 8,
) -> np.ndarray:
    """Return uint8 (H,W,3) with ``instruction`` text overlaid at the bottom."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8).copy())
    if img.mode != "RGB":
        img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    text = (instruction or "").strip()
    if not text:
        return np.array(img.convert("RGB"), dtype=np.uint8)

    wrapped = textwrap.fill(text, width=max_width_chars)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font)
    th = bbox[3] - bbox[1]
    pad = margin
    box_h = min(h // 2, th + 2 * pad + 4)
    y0 = h - box_h
    overlay = Image.new("RGBA", (w, box_h), (0, 0, 0, 160))
    img.paste(overlay, (0, y0), overlay)
    draw = ImageDraw.Draw(img, "RGBA")
    tx = pad
    ty = y0 + pad
    draw.multiline_text((tx, ty), wrapped, fill=(255, 255, 255, 255), font=font)
    return np.array(img.convert("RGB"), dtype=np.uint8)


def build_vlm_traj_visual_gif_and_frames(
    image_list: list,
    vlm_captions: list,
    vlm_steering_max_timesteps: int,
    fps_vlm: float = 2.0,
    fps_rest: float = 20.0,
) -> Tuple[Optional[bytes], Optional[np.ndarray]]:
    """Variable-duration GIF bytes and stacked uint8 RGB frames ``(T, H, W, 3)``.

    GIF bytes preserve the exact 2 fps / 20 fps timing for disk; the stacked frames are
    fed to ``wandb.Video`` (which does not support per-frame durations). Returns
    ``(None, None)`` if inputs are empty / mismatched.
    """
    from PIL import Image

    if not image_list or len(image_list) != len(vlm_captions):
        return None, None
    n = len(image_list)
    durations_ms = []
    pil_frames = []
    composed_rgb = []
    for idx in range(n):
        frame = np.asarray(image_list[idx], dtype=np.uint8)
        cap = str(vlm_captions[idx]) if vlm_captions[idx] is not None else ""
        composed = _draw_vlm_overlay_frame(frame, cap)
        composed_rgb.append(composed)
        pil_frames.append(Image.fromarray(composed))
        if idx < vlm_steering_max_timesteps:
            durations_ms.append(max(1, int(round(1000.0 / max(fps_vlm, 1e-6)))))
        else:
            durations_ms.append(max(1, int(round(1000.0 / max(fps_rest, 1e-6)))))
    buf = io.BytesIO()
    if len(pil_frames) == 1:
        pil_frames[0].save(buf, format="GIF", duration=durations_ms[0], loop=0)
    else:
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations_ms,
            loop=0,
        )
    stack = np.stack(composed_rgb, axis=0).astype(np.uint8, copy=False)
    return buf.getvalue(), stack


def _vlm_traj_wandb_avg_fps(
    num_frames: int,
    vlm_steering_max_timesteps: int,
    fps_vlm: float = 2.0,
    fps_rest: float = 20.0,
) -> float:
    """Constant MP4 fps that makes total playback match the variable-duration GIF."""
    T = num_frames
    if T <= 0:
        return fps_rest
    n_vlm = min(vlm_steering_max_timesteps, T)
    duration_s = n_vlm / max(fps_vlm, 1e-6) + max(0, T - n_vlm) / max(fps_rest, 1e-6)
    if duration_s <= 0:
        return fps_rest
    return float(np.clip(T / duration_s, 1.0, 60.0))


def log_vlm_traj_to_wandb(
    wandb_logger,
    traj: dict,
    vlm_steering_max_timesteps: int,
    *,
    output_dir: Optional[str] = None,
    wandb_key: str = "phase1/vlm_traj_video",
    gif_filename: Optional[str] = None,
    step: int = 0,
    fps_vlm: float = 2.0,
    fps_rest: float = 20.0,
) -> bool:
    """Build the overlay video for ``traj`` and log it to ``wandb_logger``.

    Returns ``True`` iff a video was actually logged (skips silently when the trajectory
    has no VLM captions or wandb is disabled). When ``output_dir`` is provided, also
    writes the variable-duration GIF to ``<output_dir>/<gif_filename>``.
    """
    captions = traj.get("vlm_traj_captions")
    images = traj.get("images")
    if not captions or not images:
        return False

    gif_bytes, frames_rgb = build_vlm_traj_visual_gif_and_frames(
        images, captions, vlm_steering_max_timesteps,
        fps_vlm=fps_vlm, fps_rest=fps_rest,
    )
    if not gif_bytes or frames_rgb is None or frames_rgb.size == 0:
        return False

    if output_dir is not None and gif_filename:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, gif_filename), "wb") as f:
            f.write(gif_bytes)

    if wandb_logger is None or not getattr(wandb_logger, "wandb_logging", False):
        return False

    avg_fps = _vlm_traj_wandb_avg_fps(
        int(frames_rgb.shape[0]), vlm_steering_max_timesteps,
        fps_vlm=fps_vlm, fps_rest=fps_rest,
    )
    vid = np.ascontiguousarray(frames_rgb.transpose(0, 3, 1, 2))
    wandb_logger.log({wandb_key: wandb.Video(vid, fps=avg_fps)}, step=step)
    return True


# ---------------------------------------------------------------------------
# Interactive per-step live preview (cv2 window or rolling PNG fallback).
# ---------------------------------------------------------------------------

def _rgb_hwc_to_bgr_preview_overlay(
    rgb_uint8: np.ndarray,
    lines: list,
    *,
    cv2_mod,
) -> np.ndarray:
    """BGR uint8 for ``cv2.imshow`` with short status lines.

    Same overlay style as ``vlm_steering.scripts.displayed_steering_libero``: green text
    on a black-stroke background, top-left, one line per entry.
    """
    bgr = np.ascontiguousarray(np.asarray(rgb_uint8, dtype=np.uint8)[:, :, ::-1])
    y = 20
    for line in lines:
        text = ("" if line is None else str(line))[:120]
        cv2_mod.putText(bgr, text, (6, y), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2_mod.LINE_AA)
        cv2_mod.putText(bgr, text, (6, y), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2_mod.LINE_AA)
        y += 18
    return bgr


class LivePreview:
    """Interactive (or rolling-PNG) per-step preview for VLM-steered rollouts.

    Resolution order, mirroring :func:`vlm_steering.scripts.displayed_steering_libero._setup_preview_sink`:

      1. ``DSRL_PHASE1_PREVIEW_PNG`` env var set, or ``force_png=True`` → write PNG only.
      2. cv2 importable and X11/HighGUI available → live OpenCV window
         (``cv2.imshow`` + ``cv2.waitKey(1)`` per step).
      3. cv2 missing or ``cv2.imshow`` raises → rolling PNG written each step.

    PNG path is ``<output_dir>/<png_filename>`` (default ``phase1_live_preview.png``);
    the file is overwritten each call so a file watcher / image viewer can poll it.
    """

    def __init__(
        self,
        output_dir: Optional[str] = None,
        *,
        window_name: str = "phase1_vlm_live",
        png_filename: str = "phase1_live_preview.png",
        force_png: bool = False,
    ) -> None:
        self.window_name = window_name
        self.png_filename = png_filename
        self.output_dir = output_dir
        self.png_path: Optional[str] = (
            os.path.join(output_dir, png_filename) if output_dir else None
        )

        env_force_png = os.environ.get("DSRL_PHASE1_PREVIEW_PNG", "").strip() not in ("", "0")
        self._force_png = bool(force_png or env_force_png)
        self._cv2 = None
        self._window_open = False
        if not self._force_png:
            try:
                import cv2  # type: ignore
                self._cv2 = cv2
            except Exception as e:  # noqa: BLE001
                print(f"[LivePreview] cv2 import failed ({e}); falling back to PNG at {self.png_path}.")
                self._cv2 = None
        if self._cv2 is None and self.png_path is None:
            # No display + no output dir → effectively a no-op.
            print("[LivePreview] no cv2 and no output_dir; live preview disabled.")

    def show(self, frame_rgb: np.ndarray, lines) -> None:
        """Render one frame. ``frame_rgb`` is HxWx3 uint8; ``lines`` is a list of strings."""
        if self._cv2 is not None:
            try:
                if not self._window_open:
                    self._cv2.namedWindow(self.window_name, self._cv2.WINDOW_NORMAL)
                    self._window_open = True
                bgr = _rgb_hwc_to_bgr_preview_overlay(frame_rgb, list(lines), cv2_mod=self._cv2)
                self._cv2.imshow(self.window_name, bgr)
                self._cv2.waitKey(1)
                return
            except Exception as e:  # noqa: BLE001
                print(f"[LivePreview] cv2.imshow failed ({e}); falling back to PNG at {self.png_path}.")
                self._cv2 = None
                self._window_open = False

        # PNG fallback path.
        if self.png_path is None:
            return
        try:
            from PIL import Image, ImageDraw, ImageFont
            img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).convert("RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 14)
            except OSError:
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
                except OSError:
                    font = ImageFont.load_default()
            y = 6
            for line in lines:
                t = ("" if line is None else str(line))[:120]
                draw.text((6, y), t, fill=(0, 255, 0, 255), font=font,
                          stroke_width=2, stroke_fill=(0, 0, 0, 255))
                y += 18
            os.makedirs(os.path.dirname(self.png_path) or ".", exist_ok=True)
            tmp_path = self.png_path + ".tmp"
            img.save(tmp_path)
            os.replace(tmp_path, self.png_path)
        except Exception as e:  # noqa: BLE001
            print(f"[LivePreview] PNG fallback failed ({e}); preview disabled.")
            self.png_path = None

    def close(self) -> None:
        if self._cv2 is not None and self._window_open:
            try:
                self._cv2.destroyWindow(self.window_name)
            except Exception:  # noqa: BLE001
                pass
            self._window_open = False

    def __enter__(self) -> "LivePreview":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()
