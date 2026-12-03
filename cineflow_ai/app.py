"""Cineflow AI Studio — No-Code Multi-Character Movie Creation Platform (Gradio UI)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Generator, Optional

import gradio as gr

from config import (
    LTX_MODEL_PATH,
    SHOT_TYPES,
    SUPPORTED_LANGUAGES,
    TRAINING_PRESETS,
    ensure_directories,
    flush_vram,
    get_paths,
)
from modules.cast_trainer import get_saved_cast, train_character_lora
from modules.keyframe_engine import generate_keyframe
from modules.video_engine import render_audio_to_video, stitch_video_clips
from modules.voice_engine import synthesize_dialogue

CUSTOM_CSS = """
body, .gradio-container {
    background: #0b0d14 !important;
    color: #e5e7eb !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.studio-header {
    background: linear-gradient(135deg, #151929 0%, #1e1b4b 55%, #0f172a 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 16px;
}
.studio-title {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #f8fafc, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.studio-subtitle {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 6px;
}
.panel-card {
    background: #111522 !important;
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
.primary-btn {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
"""


def _format_cast_gallery() -> tuple[list[tuple[str, str]], list[str]]:
    """Return gallery items [(avatar_path, caption), ...] and character names."""
    cast = get_saved_cast()
    gallery_items: list[tuple[str, str]] = []
    names: list[str] = []
    for member in cast:
        names.append(member["name"])
        if member.get("avatar_path") and os.path.isfile(member["avatar_path"]):
            caption = (
                f"{member['name']} | Token: {member['trigger_token']} | "
                f"Rank {member.get('lora_rank', 16)} ({member.get('steps', 0)} steps)"
            )
            gallery_items.append((member["avatar_path"], caption))
    return gallery_items, names


def _list_rendered_clips() -> list[str]:
    """Scan RENDERS_DIR for generated .mp4 clips sorted newest-first."""
    paths = get_paths()
    renders_dir = Path(paths["renders"])
    if not renders_dir.exists():
        return []
    clips = sorted(
        renders_dir.glob("*.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [str(p) for p in clips]


def handle_train_character(
    char_name: str,
    face_files: Optional[list],
    voice_file: Optional[str],
    preset_name: str,
    progress=gr.Progress(track_tqdm=False),
):
    """Train a character's 8-bit LoRA + normalize voice, then refresh Cast Gallery."""
    if not char_name or not char_name.strip():
        raise gr.Error("Please enter a character name (e.g., Neel, Dev, Meghla).")
    if not face_files or len(face_files) < 3:
        raise gr.Error("Please upload at least 3 (ideally 15-20) clear face photos.")
    if not voice_file:
        raise gr.Error("Please upload a ~10 second reference voice sample.")

    image_paths = [
        f.name if hasattr(f, "name") else str(f)
        for f in face_files
    ]

    def _on_progress(step: int, total: int, loss: float, msg: str) -> None:
        frac = min(1.0, max(0.0, step / max(1, total)))
        progress(frac, desc=msg)

    result = train_character_lora(
        char_name=char_name.strip(),
        image_paths=image_paths,
        voice_path=voice_file,
        preset_name=preset_name,
        progress_cb=_on_progress,
    )

    gallery_items, cast_names = _format_cast_gallery()
    status_msg = (
        f"Registered **{result['character_name']}** (`{result['trigger_token']}`) — "
        f"{result['steps']} steps complete (final loss: {result['final_loss']}).\n"
        f"Saved LoRA: `{result['lora_path']}`\n"
        f"Saved Voice: `{result['voice_path']}`"
    )
    return (
        status_msg,
        gallery_items,
        gr.update(choices=cast_names),
    )


def handle_refresh_cast():
    """Refresh Cast Gallery and Tab 2 character checkboxes."""
    gallery_items, cast_names = _format_cast_gallery()
    return gallery_items, gr.update(choices=cast_names)


def handle_update_speaker_choices(selected_chars: list[str]):
    """Update Active Speaker dropdown dynamically from checked scene characters."""
    choices = list(selected_chars or []) + ["None / Silent Reaction"]
    default_val = choices[0] if choices else "None / Silent Reaction"
    return gr.update(choices=choices, value=default_val)


def handle_generate_movie_clip(
    selected_characters: list[str],
    active_speaker: str,
    shot_type: str,
    language: str,
    dialogue_text: str,
    scene_action_prompt: str,
    ltx_model_path: str,
) -> Generator[tuple[str, Optional[str], Optional[str], Optional[str], object], None, None]:
    """
    Execute the sequential 3-stage pipeline with strict VRAM cleanup between stages:
      Stage 1: Voice Cloning (IndicF5 / Chatterbox) -> flush_vram()
      Stage 2: Multi-LoRA Keyframe Generation -> flush_vram()
      Stage 3: 29GB LTX-2.3 A2V Rendering -> flush_vram()
    """
    if not selected_characters:
        raise gr.Error("Select at least one character in 'Who is in this scene?'.")

    if active_speaker != "None / Silent Reaction" and not (dialogue_text or "").strip():
        raise gr.Error(
            "Enter dialogue text for the active speaker, or select 'None / Silent Reaction'."
        )

    # Stage 1: Voice Synthesis
    yield (
        "Stage 1/3: Synthesizing character dialogue (Voice Engine)...",
        None,
        None,
        None,
        gr.update(),
    )
    voice_res = synthesize_dialogue(
        speaker_name=active_speaker,
        dialogue_text=dialogue_text or "",
        language=language,
    )
    flush_vram("pipeline_stage_1_voice")

    # Stage 2: Multi-LoRA Cinematic Keyframe
    yield (
        f"Stage 1/3 Done ({voice_res['engine']}, {voice_res['duration_sec']}s).\n"
        f"Stage 2/3: Generating Multi-LoRA Keyframe ({shot_type})...",
        None,
        None,
        None,
        gr.update(),
    )
    keyframe_res = generate_keyframe(
        selected_characters=selected_characters,
        active_speaker=active_speaker,
        shot_type=shot_type,
        scene_action_prompt=scene_action_prompt or "",
    )
    keyframe_path = keyframe_res["keyframe_path"]
    flush_vram("pipeline_stage_2_keyframe")

    # Stage 3: 29GB LTX-2.3 Audio-to-Video Render
    yield (
        f"Stage 2/3 Done (LoRAs: {', '.join(keyframe_res['loaded_loras']) or 'Base'}).\n"
        "Stage 3/3: Rendering Lip-Synced Video via LTX-2.3 (CPU Offload)...",
        keyframe_path,
        None,
        None,
        gr.update(),
    )
    video_res = render_audio_to_video(
        keyframe_path=keyframe_path,
        audio_path=voice_res["audio_path"],
        action_prompt=scene_action_prompt or keyframe_res["smart_prompt"],
        ltx_model_path=(ltx_model_path or "").strip() or LTX_MODEL_PATH,
    )
    video_path = video_res["video_path"]
    flush_vram("pipeline_stage_3_video")

    updated_clips = _list_rendered_clips()
    final_status = (
        f"Render Complete! ({video_res['duration_sec']}s @ {video_res['fps']}fps)\n"
        f"Voice: {voice_res['engine']} | Keyframe Prompt: {keyframe_res['smart_prompt']}\n"
        f"Saved to: {video_path}"
    )
    yield (
        final_status,
        keyframe_path,
        video_path,
        video_path,
        gr.update(choices=updated_clips),
    )


def handle_refresh_clips():
    clips = _list_rendered_clips()
    return gr.update(choices=clips)


def handle_stitch_clips(selected_clips: list[str], output_name: str):
    if not selected_clips:
        raise gr.Error("Select at least one rendered clip to stitch.")
    stitched_path = stitch_video_clips(
        clip_paths=selected_clips,
        output_filename=(output_name or "").strip() or None,
    )
    return (
        f"Movie sequence stitched successfully: `{stitched_path}`",
        stitched_path,
        stitched_path,
    )


def build_app() -> gr.Blocks:
    ensure_directories()
    initial_gallery, initial_cast_names = _format_cast_gallery()
    initial_clips = _list_rendered_clips()

    theme = gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="slate",
    )

    with gr.Blocks(title="Cineflow AI Studio", theme=theme, css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div class="studio-header">
                <h1 class="studio-title">Cineflow AI Studio</h1>
                <div class="studio-subtitle">
                    No-Code Multi-Character AI Movie Creation Platform &bull;
                    Colab T4 (15GB VRAM) Optimized &bull; Sequential Load/Unload Pipeline
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # ----------------------------------------------------------------
            # TAB 1: Cast & Voice Library
            # ----------------------------------------------------------------
            with gr.Tab("1. Cast & Voice Library"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Register New Character")
                        char_name_in = gr.Textbox(
                            label="Character Name",
                            placeholder="e.g., Neel, Dev, Meghla, Rohini, Rohini_Baba",
                        )
                        face_photos_in = gr.File(
                            label="Reference Face Photos (15–20 clear photos)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        voice_sample_in = gr.Audio(
                            label="10-Second Reference Voice Sample",
                            type="filepath",
                        )
                        preset_in = gr.Radio(
                            label="Training Preset",
                            choices=list(TRAINING_PRESETS.keys()),
                            value="Fast Test (500 steps)",
                        )
                        train_btn = gr.Button(
                            "Train Character LoRA & Save Voice",
                            variant="primary",
                            elem_classes=["primary-btn"],
                        )
                        train_status_out = gr.Markdown("Ready to register a new character.")

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Saved Cast Gallery (Google Drive)")
                        refresh_cast_btn = gr.Button("Refresh Cast Library")
                        cast_gallery = gr.Gallery(
                            label="Registered Characters",
                            value=initial_gallery,
                            columns=3,
                            height=460,
                            object_fit="cover",
                        )

            # ----------------------------------------------------------------
            # TAB 2: Multi-Character Scene Director
            # ----------------------------------------------------------------
            with gr.Tab("2. Multi-Character Scene Director"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Scene Cast & Framing")
                        scene_chars_in = gr.CheckboxGroup(
                            label="Who is in this scene?",
                            choices=initial_cast_names,
                        )
                        active_speaker_in = gr.Dropdown(
                            label="Who is Speaking?",
                            choices=["None / Silent Reaction"],
                            value="None / Silent Reaction",
                        )
                        shot_type_in = gr.Dropdown(
                            label="Shot Framing (Smart Lip-Sync Prevention)",
                            choices=SHOT_TYPES,
                            value=SHOT_TYPES[0],
                        )
                        language_in = gr.Dropdown(
                            label="Dialogue Language",
                            choices=SUPPORTED_LANGUAGES,
                            value="Bengali",
                        )
                        dialogue_in = gr.Textbox(
                            label="Dialogue Script",
                            placeholder="Enter dialogue in Bengali, Hindi, or Indian English...",
                            lines=3,
                        )
                        action_prompt_in = gr.Textbox(
                            label="Scene & Camera Action",
                            placeholder="e.g., Rainy Kolkata evening on a balcony, warm tungsten light, slow dolly-in",
                            lines=3,
                        )
                        ltx_path_in = gr.Textbox(
                            label="LTX-2.3 Model Path (Google Drive)",
                            value=LTX_MODEL_PATH,
                        )
                        generate_btn = gr.Button(
                            "Generate Movie Clip",
                            variant="primary",
                            elem_classes=["primary-btn"],
                        )

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Live Pipeline Output")
                        pipeline_status_out = gr.Textbox(
                            label="Pipeline Stage Status",
                            value="Waiting for scene direction...",
                            lines=4,
                            interactive=False,
                        )
                        keyframe_preview_out = gr.Image(
                            label="Generated Multi-LoRA Keyframe Preview",
                            type="filepath",
                            height=260,
                        )
                        final_video_out = gr.Video(
                            label="Final Lip-Synced Movie Clip",
                            height=300,
                        )
                        clip_download_out = gr.File(label="Download Rendered Clip (.mp4)")

            # ----------------------------------------------------------------
            # TAB 3: Scene Timeline & Merger
            # ----------------------------------------------------------------
            with gr.Tab("3. Scene Timeline & Merger"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Select Rendered Clips from Google Drive")
                        refresh_clips_btn = gr.Button("Refresh Clip List")
                        timeline_clips_in = gr.CheckboxGroup(
                            label="Rendered Clips (select in sequence order)",
                            choices=initial_clips,
                        )
                        stitched_name_in = gr.Textbox(
                            label="Output Movie Filename",
                            placeholder="cineflow_final_cut.mp4",
                        )
                        stitch_btn = gr.Button(
                            "Stitch Movie Sequence",
                            variant="primary",
                            elem_classes=["primary-btn"],
                        )
                        stitch_status_out = gr.Markdown("Select clips above to merge.")

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("### Final Stitched Movie")
                        stitched_video_out = gr.Video(label="Stitched Movie Sequence", height=360)
                        stitched_download_out = gr.File(label="Download Final Movie (.mp4)")

        # Event wiring
        train_btn.click(
            fn=handle_train_character,
            inputs=[char_name_in, face_photos_in, voice_sample_in, preset_in],
            outputs=[train_status_out, cast_gallery, scene_chars_in],
        )
        refresh_cast_btn.click(
            fn=handle_refresh_cast,
            inputs=[],
            outputs=[cast_gallery, scene_chars_in],
        )
        scene_chars_in.change(
            fn=handle_update_speaker_choices,
            inputs=[scene_chars_in],
            outputs=[active_speaker_in],
        )
        generate_btn.click(
            fn=handle_generate_movie_clip,
            inputs=[
                scene_chars_in,
                active_speaker_in,
                shot_type_in,
                language_in,
                dialogue_in,
                action_prompt_in,
                ltx_path_in,
            ],
            outputs=[
                pipeline_status_out,
                keyframe_preview_out,
                final_video_out,
                clip_download_out,
                timeline_clips_in,
            ],
        )
        refresh_clips_btn.click(
            fn=handle_refresh_clips,
            inputs=[],
            outputs=[timeline_clips_in],
        )
        stitch_btn.click(
            fn=handle_stitch_clips,
            inputs=[timeline_clips_in, stitched_name_in],
            outputs=[stitch_status_out, stitched_video_out, stitched_download_out],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Cineflow AI Studio Gradio Dashboard")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--server-name", default="0.0.0.0", help="Server host")
    parser.add_argument("--server-port", type=int, default=7860, help="Server port")
    args = parser.parse_args()

    demo = build_app()
    demo.queue(max_size=8).launch(
        share=args.share,
        server_name=args.server_name,
        server_port=args.server_port,
    )


if __name__ == "__main__":
    main()
