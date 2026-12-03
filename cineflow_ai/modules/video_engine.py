"""29GB LTX-2.3 Audio-to-Video (A2V) Renderer with Sequential CPU Offloading."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import soundfile as sf
from PIL import Image

from config import LTX_MODEL_PATH, LTX_REPO_ID, flush_vram, get_paths


def _mux_audio_into_video(video_path: Path, audio_path: str, final_path: Path) -> str:
    """Mux synthesized dialogue WAV into the rendered MP4 clip using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(final_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Fallback to moviepy if ffmpeg CLI flags fail
        from moviepy.editor import AudioFileClip, VideoFileClip

        with VideoFileClip(str(video_path)) as vclip, AudioFileClip(str(audio_path)) as aclip:
            dur = min(vclip.duration, aclip.duration) if aclip.duration else vclip.duration
            combined = vclip.subclip(0, dur).set_audio(aclip.subclip(0, dur))
            combined.write_videofile(
                str(final_path),
                codec="libx264",
                audio_codec="aac",
                logger=None,
            )
    return str(final_path)


def _load_ltx_pipeline(model_path: str):
    """
    Load the 29GB LTX-2.3 FP8 model with sequential CPU offloading so it runs
    safely inside Google Colab's 15GB T4 VRAM without OOM.
    """
    import torch
    from diffusers import LTXImageToVideoPipeline

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    if model_path and os.path.isfile(model_path):
        pipe = LTXImageToVideoPipeline.from_single_file(
            model_path,
            torch_dtype=dtype,
        )
    else:
        pipe = LTXImageToVideoPipeline.from_pretrained(
            LTX_REPO_ID,
            torch_dtype=dtype,
        )

    if torch.cuda.is_available():
        # Sequential CPU offload keeps only the active layer on the 15GB T4 GPU
        if hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.enable_model_cpu_offload()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    return pipe


def render_audio_to_video(
    keyframe_path: str,
    audio_path: str,
    action_prompt: str,
    ltx_model_path: Optional[str] = None,
    fps: int = 24,
    width: int = 768,
    height: int = 448,
    num_inference_steps: int = 30,
    guidance_scale: float = 3.5,
) -> dict:
    """
    Render a lip-synced cinematic video clip (.mp4) from:
      1. Keyframe image
      2. Synthesized dialogue .wav
      3. Camera / action prompt
    Saves output to /content/drive/MyDrive/Cineflow_AI/renders/ and flushes VRAM.
    """
    if not keyframe_path or not os.path.isfile(keyframe_path):
        raise FileNotFoundError(f"Keyframe image not found: {keyframe_path}")
    if not audio_path or not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Dialogue audio not found: {audio_path}")

    import torch
    from diffusers.utils import export_to_video

    paths = get_paths()
    renders_dir = Path(paths["renders"])
    renders_dir.mkdir(parents=True, exist_ok=True)

    audio_info = sf.info(audio_path)
    duration_sec = max(2.0, float(audio_info.duration))
    # LTX expects (8 * k + 1) frames; cap at 121 frames (~5s) per clip for T4 safety
    raw_frames = min(121, max(25, int(round(duration_sec * fps))))
    num_frames = ((raw_frames - 1) // 8) * 8 + 1

    clip_id = uuid.uuid4().hex[:8]
    raw_video_path = renders_dir / f"raw_{clip_id}.mp4"
    final_video_path = renders_dir / f"cineflow_clip_{clip_id}.mp4"

    resolved_model = ltx_model_path or LTX_MODEL_PATH
    pipe = None

    try:
        with Image.open(keyframe_path) as im:
            init_image = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

        pipe = _load_ltx_pipeline(resolved_model)

        prompt = (
            f"{action_prompt.strip()}, natural lip-sync matching speech cadence, "
            "subtle facial micro-expressions, smooth cinematic camera motion, 24fps film"
        )
        negative_prompt = (
            "worst quality, inconsistent motion, blurry, jittery, distorted mouth, static freeze"
        )

        # Pass audio_path if supported by the installed LTX-2.3 A2V pipeline;
        # otherwise render I2V and mux the synthesized dialogue track cleanly.
        call_kwargs = {
            "image": init_image,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        }

        import inspect

        sig = inspect.signature(pipe.__call__)
        if "audio_path" in sig.parameters:
            call_kwargs["audio_path"] = audio_path
        elif "audio" in sig.parameters:
            audio_data, _ = sf.read(audio_path, dtype="float32")
            call_kwargs["audio"] = audio_data

        with torch.inference_mode():
            output = pipe(**call_kwargs)

        frames = output.frames[0]
        export_to_video(frames, str(raw_video_path), fps=fps)
        _mux_audio_into_video(raw_video_path, audio_path, final_video_path)

        if raw_video_path.is_file():
            raw_video_path.unlink()

        return {
            "video_path": str(final_video_path),
            "num_frames": num_frames,
            "fps": fps,
            "duration_sec": round(num_frames / float(fps), 2),
            "model_source": resolved_model if os.path.isfile(resolved_model) else LTX_REPO_ID,
        }
    finally:
        del pipe
        flush_vram("video_engine_complete")


def stitch_video_clips(clip_paths: list[str], output_filename: Optional[str] = None) -> str:
    """Stitch multiple rendered MP4 clips from Google Drive into a continuous movie sequence."""
    valid_clips = [p for p in clip_paths if p and os.path.isfile(p)]
    if len(valid_clips) < 1:
        raise ValueError("Select at least one valid video clip to stitch.")

    paths = get_paths()
    renders_dir = Path(paths["renders"])
    renders_dir.mkdir(parents=True, exist_ok=True)

    out_name = output_filename or f"cineflow_movie_{uuid.uuid4().hex[:6]}.mp4"
    if not out_name.endswith(".mp4"):
        out_name += ".mp4"
    output_path = renders_dir / out_name

    from moviepy.editor import VideoFileClip, concatenate_videoclips

    loaded_clips = []
    final_clip = None
    try:
        for path in valid_clips:
            loaded_clips.append(VideoFileClip(path))
        final_clip = concatenate_videoclips(loaded_clips, method="compose")
        final_clip.write_videofile(
            str(output_path),
            codec="libx264",
            audio_codec="aac",
            fps=24,
            logger=None,
        )
        return str(output_path)
    finally:
        if final_clip is not None:
            final_clip.close()
        for c in loaded_clips:
            c.close()
        flush_vram("stitch_video_clips")
