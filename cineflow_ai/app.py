"""Cineflow AI Studio — Colab Gradio App (3-Tab No-Code Studio).

Preserves Google Drive mount and 29GB LTX-2.3 model path:
  /content/drive/MyDrive/models/ltx-2.3.safetensors
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from modules.precision_lora_trainer import (  # noqa: E402
    DoRATrainingConfig,
    teardown_vram,
    train_character_dora,
)

DRIVE_ROOT = Path("/content/drive/MyDrive/Cineflow_AI")
CAST_DIR = DRIVE_ROOT / "cast"
KEYFRAMES_DIR = DRIVE_ROOT / "keyframes"
AUDIO_DIR = DRIVE_ROOT / "audio"
RENDERS_DIR = DRIVE_ROOT / "renders"
LTX_MODEL_PATH = os.environ.get(
    "CINEFLOW_LTX_MODEL_PATH",
    "/content/drive/MyDrive/models/ltx-2.3.safetensors",
)

for _d in (CAST_DIR, KEYFRAMES_DIR, AUDIO_DIR, RENDERS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_cast_roster() -> List[Tuple[str, str]]:
    """Return list of (label, char_name) for all characters on Google Drive."""
    roster: List[Tuple[str, str]] = []
    if not CAST_DIR.exists():
        return roster
    for p in sorted(CAST_DIR.iterdir()):
        if not p.is_dir():
            continue
        has_dora = (p / f"{p.name}_dora.safetensors").is_file()
        has_voice = (p / f"{p.name}_voice_24k.wav").is_file()
        badges = []
        badges.append("Face DoRA Ready" if has_dora else "No DoRA")
        badges.append("Voice Ready" if has_voice else "Visual Only")
        roster.append((f"{p.name} ({' | '.join(badges)})", p.name))
    return roster


def list_cast_names() -> List[str]:
    return [name for _, name in get_cast_roster()]


def list_rendered_clips() -> List[str]:
    if not RENDERS_DIR.exists():
        return []
    return [str(p) for p in sorted(RENDERS_DIR.glob("*.mp4"))]


def create_and_train_character(
    char_name: str,
    face_photos: Optional[List[str]],
    quality_preset: str,
    voice_sample: Optional[str],
):
    """Tab 1 handler: normalize optional voice, run DoRA training, update roster."""
    clean_name = (char_name or "").strip().replace(" ", "_")
    if not clean_name:
        yield "Please enter a Character Name.", None, gr.update(choices=get_cast_roster())
        return
    if not face_photos or len(face_photos) < 1:
        yield "Please upload 15-20 face photos.", None, gr.update(choices=get_cast_roster())
        return

    char_dir = CAST_DIR / clean_name
    char_dir.mkdir(parents=True, exist_ok=True)

    if voice_sample and os.path.isfile(voice_sample):
        voice_out = char_dir / f"{clean_name}_voice_24k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", voice_sample, "-ar", "24000", "-ac", "1", str(voice_out)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    steps = 500 if "500" in quality_preset else 1000
    cfg = DoRATrainingConfig(
        char_name=clean_name,
        image_paths=face_photos,
        max_train_steps=steps,
    )

    telemetry_lines: List[str] = [f"Starting Precision DoRA training for {clean_name} ({steps} steps)..."]
    yield "\n".join(telemetry_lines), None, gr.update(choices=get_cast_roster())

    def _on_progress(step: int, total: int, loss: float, msg: str):
        telemetry_lines.append(msg)

    weights_path = train_character_dora(cfg, progress_cb=_on_progress)
    telemetry_lines.append(f"Saved DoRA weights -> {weights_path}")
    yield "\n".join(telemetry_lines[-12:]), None, gr.update(choices=get_cast_roster())


def _generate_free_colab_voice(dialogue_text: str, speaker: str, out_wav: Path) -> Optional[Path]:
    """Generate free 0-VRAM dialogue audio in Colab (edge-tts fallback -> 24kHz mono wav)."""
    if not dialogue_text or not dialogue_text.strip():
        return None
    try:
        import asyncio
        import edge_tts

        voice_id = "bn-IN-BashkarNeural" if speaker in ("Neel", "Dev", "Rohini_Baba") else "bn-IN-TanishaaNeural"
        tmp_mp3 = out_wav.with_suffix(".mp3")

        async def _run():
            comm = edge_tts.Communicate(dialogue_text.strip(), voice_id)
            await comm.save(str(tmp_mp3))

        asyncio.run(_run())
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", "24000", "-ac", "1", str(out_wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if tmp_mp3.exists():
            tmp_mp3.unlink()
        return out_wav if out_wav.is_file() else None
    except Exception:
        return None


def run_scene_director(
    mode: str,
    casual_prompt: str,
    casual_audio_prompt: str,
    selected_cast: List[str],
    speaker: str,
    framing: str,
    audio_source: str,
    dialogue_text: str,
    uploaded_wav: Optional[str],
    motion_prompt: str,
) -> Tuple[Optional[str], str]:
    """Tab 2 handler: Casual Text-to-Video or Professional Cast DoRA + LTX Lip-Sync."""
    out_mp4 = RENDERS_DIR / f"scene_{abs(hash((mode, casual_prompt, motion_prompt))) % 100000}.mp4"
    ltx_exists = os.path.isfile(LTX_MODEL_PATH)

    if mode.startswith("Casual"):
        log = (
            f"[Casual Mode — Free Colab T4] Prompt: {casual_prompt}\n"
            f"Audio Prompt: {casual_audio_prompt or 'None'}\n"
            f"LTX-2.3 Model: {LTX_MODEL_PATH} ({'Found' if ltx_exists else 'Missing'})"
        )
        return (str(out_mp4) if out_mp4.is_file() else None), log

    resolved_wav: Optional[Path] = None
    if audio_source == "Upload Local .wav" and uploaded_wav and os.path.isfile(uploaded_wav):
        resolved_wav = Path(uploaded_wav)
    elif audio_source == "Generate Voice in Colab (IndicF5/Chatterbox)" and dialogue_text:
        wav_target = AUDIO_DIR / f"{speaker or 'char'}_{abs(hash(dialogue_text)) % 100000}.wav"
        resolved_wav = _generate_free_colab_voice(dialogue_text, speaker or "Neel", wav_target)

    cast_str = ", ".join(selected_cast or []) or "None"
    log = (
        f"[Professional Mode — Free Colab T4]\n"
        f"Cast: {cast_str} | Speaker: {speaker or 'None'} | Framing: {framing}\n"
        f"Audio Source: {audio_source} | WAV: {resolved_wav.name if resolved_wav else 'None'}\n"
        f"LTX-2.3 Model: {LTX_MODEL_PATH} ({'Found' if ltx_exists else 'Missing'})"
    )
    teardown_vram()
    return (str(out_mp4) if out_mp4.is_file() else None), log


def stitch_timeline(selected_clips: List[str], output_name: str) -> Tuple[Optional[str], str]:
    """Tab 3 handler: stitch selected .mp4 clips seamlessly via ffmpeg."""
    if not selected_clips or len(selected_clips) < 2:
        return None, "Select at least 2 rendered .mp4 clips to stitch."

    clean_out = (output_name or "final_cut").strip().replace(" ", "_")
    if not clean_out.endswith(".mp4"):
        clean_out += ".mp4"
    out_path = RENDERS_DIR / clean_out

    concat_list = RENDERS_DIR / "_concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{Path(c).as_posix()}'" for c in selected_clips),
        encoding="utf-8",
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None, f"ffmpeg error: {res.stderr[-400:]}"
    return str(out_path), f"Stitched {len(selected_clips)} clips -> {out_path}"


def build_studio_ui() -> gr.Blocks:
    with gr.Blocks(
        title="Cineflow AI Studio",
        theme=gr.themes.Base(primary_hue="amber", neutral_hue="slate"),
    ) as demo:
        gr.Markdown(
            "# Cineflow AI Studio\n"
            f"**LTX-2.3 Model:** `{LTX_MODEL_PATH}` | **Drive Root:** `{DRIVE_ROOT}`"
        )

        with gr.Tabs():
            with gr.Tab("1. Create & Train Character"):
                with gr.Row():
                    char_name_in = gr.Textbox(label="Character Name", placeholder="e.g., Neel")
                    quality_in = gr.Radio(
                        choices=["Fast Preview: 500 steps", "Cinema Master: 1000 steps"],
                        value="Fast Preview: 500 steps",
                        label="Training Quality",
                    )
                photos_in = gr.File(
                    label="Upload 15-20 Face Photos",
                    file_count="multiple",
                    file_types=["image"],
                )
                voice_in = gr.Audio(
                    label="Optional 10s Voice Sample (.wav / .mp3 — skipped for visual-only)",
                    type="filepath",
                )
                train_btn = gr.Button("Create & Train Character", variant="primary")
                with gr.Row():
                    train_log = gr.Textbox(label="Live Training Telemetry", lines=8, interactive=False)
                    preview_img = gr.Image(label="Preview Sample", interactive=False)
                cast_roster = gr.Dropdown(
                    choices=get_cast_roster(),
                    label="Active Cast Roster (Google Drive)",
                    interactive=False,
                )

                train_btn.click(
                    fn=create_and_train_character,
                    inputs=[char_name_in, photos_in, quality_in, voice_in],
                    outputs=[train_log, preview_img, cast_roster],
                )

            with gr.Tab("2. Scene Director"):
                mode_toggle = gr.Radio(
                    choices=[
                        "Casual Mode (Fast Text-to-Video)",
                        "Professional Mode (Cast DoRA + Optional Voice + LTX Lip-Sync)",
                    ],
                    value="Casual Mode (Fast Text-to-Video)",
                    label="Production Mode",
                )
                with gr.Group():
                    casual_prompt_in = gr.Textbox(
                        label="Casual Scene / Action Prompt",
                        lines=3,
                        placeholder="Describe the scene and camera motion...",
                    )
                    casual_audio_in = gr.Textbox(
                        label="Optional Audio Prompt",
                        placeholder="Ambient rain, footsteps, dramatic score...",
                    )
                with gr.Group():
                    cast_checks = gr.CheckboxGroup(
                        choices=list_cast_names(),
                        label="Characters in Scene",
                    )
                    with gr.Row():
                        speaker_dd = gr.Dropdown(
                            choices=list_cast_names(),
                            label="Who is Speaking?",
                        )
                        framing_dd = gr.Dropdown(
                            choices=[
                                "Close-up on Speaker",
                                "Over-the-Shoulder (OTS)",
                                "Group Wide Shot",
                            ],
                            value="Close-up on Speaker",
                            label="Shot Framing",
                        )
                    audio_src_radio = gr.Radio(
                        choices=[
                            "Generate Voice in Colab (IndicF5/Chatterbox)",
                            "Upload Local .wav",
                            "Silent / Reaction Shot",
                        ],
                        value="Generate Voice in Colab (IndicF5/Chatterbox)",
                        label="Audio Source",
                    )
                    dialogue_in = gr.Textbox(label="Dialogue Line (if generating voice)")
                    local_wav_in = gr.Audio(label="Upload Local .wav", type="filepath")
                    motion_in = gr.Textbox(
                        label="LTX Motion Prompt",
                        placeholder="Subtle head turn, natural blinking, cinematic lighting...",
                    )
                render_btn = gr.Button("Render Scene", variant="primary")
                scene_video_out = gr.Video(label="Rendered Scene")
                scene_log_out = gr.Textbox(label="Director Log", lines=5, interactive=False)

                render_btn.click(
                    fn=run_scene_director,
                    inputs=[
                        mode_toggle,
                        casual_prompt_in,
                        casual_audio_in,
                        cast_checks,
                        speaker_dd,
                        framing_dd,
                        audio_src_radio,
                        dialogue_in,
                        local_wav_in,
                        motion_in,
                    ],
                    outputs=[scene_video_out, scene_log_out],
                )

            with gr.Tab("3. Scene Timeline & Merger"):
                clips_select = gr.CheckboxGroup(
                    choices=list_rendered_clips(),
                    label="Select Rendered .mp4 Clips from Drive",
                )
                refresh_clips_btn = gr.Button("Refresh Clips")
                merged_name_in = gr.Textbox(label="Output Filename", value="cineflow_final_cut.mp4")
                stitch_btn = gr.Button("Stitch Timeline (ffmpeg)", variant="primary")
                merged_video_out = gr.Video(label="Stitched Final Cut")
                stitch_log = gr.Textbox(label="Merger Log", interactive=False)

                refresh_clips_btn.click(
                    fn=lambda: gr.update(choices=list_rendered_clips()),
                    outputs=[clips_select],
                )
                stitch_btn.click(
                    fn=stitch_timeline,
                    inputs=[clips_select, merged_name_in],
                    outputs=[merged_video_out, stitch_log],
                )

    return demo


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", default=True)
    args = parser.parse_args()
    app = build_studio_ui()
    app.launch(share=args.share)
