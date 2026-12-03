"""Cineflow AI Studio - Local Dialogue & Voice Training Engine.

Standalone local Gradio application for cloning/fine-tuning character voices
(Neel, Dev, Meghla, Rohini, Rohini_Baba) from 10-second voice samples and
generating realistic Bengali, Hindi, and Indian English dialogue .wav files.
Supports Chatterbox Multilingual and AI4Bharat IndicF5 backends.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import numpy as np
import soundfile as sf
import torch

BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = BASE_DIR / "character_voices"
OUTPUTS_DIR = BASE_DIR / "generated_dialogue"
VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CAST = ["Neel", "Dev", "Meghla", "Rohini", "Rohini_Baba"]
SUPPORTED_LANGUAGES = {
    "Bengali (bn)": "bn",
    "Hindi (hi)": "hi",
    "Indian English (en-IN)": "en",
}

_MODEL_CACHE: dict[str, object] = {}


def normalize_audio_24k_mono(input_path: str, output_path: Path) -> Path:
    """Normalize an uploaded audio file to 24kHz mono WAV."""
    import librosa

    audio, _ = librosa.load(input_path, sr=24000, mono=True)
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 1.0
    if peak > 0:
        audio = audio / max(peak, 1e-6) * 0.95
    sf.write(str(output_path), audio, 24000, subtype="PCM_16")
    return output_path


def register_character_voice(
    character_name: str,
    custom_name: str,
    sample_audio: Optional[str],
) -> Tuple[str, list[str]]:
    """Save and normalize a 10-second reference voice sample for a character."""
    name = (custom_name or character_name or "").strip().replace(" ", "_")
    if not name:
        return "Please select or enter a character name.", list_registered_voices()
    if not sample_audio or not os.path.isfile(sample_audio):
        return "Please upload a 10-second .wav or .mp3 voice sample.", list_registered_voices()

    char_dir = VOICES_DIR / name
    char_dir.mkdir(parents=True, exist_ok=True)
    out_wav = char_dir / f"{name}_ref_24k.wav"
    normalize_audio_24k_mono(sample_audio, out_wav)
    return (
        f"Registered voice for '{name}' -> {out_wav.name} (24kHz mono).",
        list_registered_voices(),
    )


def list_registered_voices() -> list[str]:
    """Return all registered character voices plus default cast names."""
    existing = {p.name for p in VOICES_DIR.iterdir() if p.is_dir()}
    combined = list(DEFAULT_CAST) + sorted(existing - set(DEFAULT_CAST))
    return combined


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_chatterbox(multilingual: bool = True):
    key = "chatterbox_mtl" if multilingual else "chatterbox_en"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    device = _get_device()
    if multilingual:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    else:
        from chatterbox.tts import ChatterboxTTS

        model = ChatterboxTTS.from_pretrained(device=device)
    _MODEL_CACHE[key] = model
    return model


def _load_indicf5():
    if "indicf5" in _MODEL_CACHE:
        return _MODEL_CACHE["indicf5"]
    from transformers import AutoModel

    device = _get_device()
    model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True).to(device)
    _MODEL_CACHE["indicf5"] = model
    return model


def generate_dialogue(
    character_name: str,
    language_label: str,
    engine: str,
    dialogue_text: str,
    exaggeration: float,
    cfg_weight: float,
    override_sample: Optional[str],
) -> Tuple[Optional[str], str]:
    """Generate a .wav dialogue file using Chatterbox Multilingual or AI4Bharat IndicF5."""
    if not dialogue_text or not dialogue_text.strip():
        return None, "Please enter dialogue text."

    lang_code = SUPPORTED_LANGUAGES.get(language_label, "en")
    ref_wav: Optional[Path] = None

    if override_sample and os.path.isfile(override_sample):
        tmp_ref = Path(tempfile.gettempdir()) / f"{character_name}_tmp_24k.wav"
        ref_wav = normalize_audio_24k_mono(override_sample, tmp_ref)
    else:
        candidate = VOICES_DIR / character_name / f"{character_name}_ref_24k.wav"
        if candidate.is_file():
            ref_wav = candidate

    if ref_wav is None:
        return None, (
            f"No voice sample found for '{character_name}'. "
            "Upload a 10s sample in the Voice Cloning tab or via Override Sample."
        )

    out_file = OUTPUTS_DIR / f"{character_name}_{lang_code}_{abs(hash(dialogue_text)) % 100000}.wav"

    try:
        if engine == "AI4Bharat IndicF5":
            model = _load_indicf5()
            audio = model(
                dialogue_text.strip(),
                ref_audio_path=str(ref_wav),
                ref_text="",
            )
            if isinstance(audio, torch.Tensor):
                audio_np = audio.squeeze().detach().cpu().numpy()
            else:
                audio_np = np.asarray(audio, dtype=np.float32)
            sf.write(str(out_file), audio_np, 24000, subtype="PCM_16")
        else:
            model = _load_chatterbox(multilingual=True)
            wav = model.generate(
                dialogue_text.strip(),
                language_id=lang_code,
                audio_prompt_path=str(ref_wav),
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
            audio_np = wav.squeeze().detach().cpu().numpy()
            sr = getattr(model, "sr", 24000)
            sf.write(str(out_file), audio_np, sr, subtype="PCM_16")

        return str(out_file), f"Generated dialogue: {out_file.name}"
    except Exception as exc:
        return None, f"Generation failed ({engine}): {exc}"


def build_ui() -> gr.Blocks:
    """Build the dark-themed Cineflow Local Voice Studio Gradio interface."""
    with gr.Blocks(
        title="Cineflow AI Studio — Local Voice & Dialogue Engine",
        theme=gr.themes.Base(primary_hue="amber", neutral_hue="slate"),
    ) as demo:
        gr.Markdown(
            "# Cineflow AI Studio — Local Voice & Dialogue Engine\n"
            "Clone character voices from 10-second samples and generate **Bengali, Hindi, and Indian English** "
            "dialogue `.wav` files locally using **Chatterbox Multilingual** or **AI4Bharat IndicF5**."
        )

        with gr.Tabs():
            with gr.Tab("1. Clone & Register Character Voice"):
                with gr.Row():
                    cast_dropdown = gr.Dropdown(
                        choices=DEFAULT_CAST,
                        value="Neel",
                        label="Cast Character",
                    )
                    custom_char_input = gr.Textbox(
                        label="Or Custom Character Name",
                        placeholder="Leave blank to use selected cast character",
                    )
                sample_upload = gr.Audio(
                    label="10-Second Reference Voice Sample (.wav / .mp3)",
                    type="filepath",
                )
                register_btn = gr.Button("Normalize (24kHz Mono) & Save Voice", variant="primary")
                register_status = gr.Textbox(label="Status", interactive=False)

            with gr.Tab("2. Generate Dialogue (.wav)"):
                with gr.Row():
                    gen_char = gr.Dropdown(
                        choices=list_registered_voices(),
                        value="Neel",
                        label="Character",
                    )
                    gen_lang = gr.Dropdown(
                        choices=list(SUPPORTED_LANGUAGES.keys()),
                        value="Bengali (bn)",
                        label="Language",
                    )
                    gen_engine = gr.Radio(
                        choices=["Chatterbox Multilingual", "AI4Bharat IndicF5"],
                        value="Chatterbox Multilingual",
                        label="TTS Engine",
                    )
                dialogue_box = gr.Textbox(
                    lines=4,
                    label="Dialogue Script",
                    placeholder="Enter Bengali, Hindi, or Indian English dialogue...",
                )
                with gr.Row():
                    exaggeration_slider = gr.Slider(0.1, 1.5, value=0.5, step=0.05, label="Emotion / Exaggeration")
                    cfg_slider = gr.Slider(0.1, 1.0, value=0.5, step=0.05, label="Voice Adherence (CFG)")
                override_audio = gr.Audio(
                    label="Optional One-Off Reference Sample Override",
                    type="filepath",
                )
                gen_btn = gr.Button("Generate Dialogue .wav", variant="primary")
                out_audio = gr.Audio(label="Generated Dialogue", type="filepath")
                gen_status = gr.Textbox(label="Generation Log", interactive=False)

        def _on_register(c_name, custom_name, audio_path):
            msg, updated = register_character_voice(c_name, custom_name, audio_path)
            return msg, gr.update(choices=updated)

        register_btn.click(
            fn=_on_register,
            inputs=[cast_dropdown, custom_char_input, sample_upload],
            outputs=[register_status, gen_char],
        )

        gen_btn.click(
            fn=generate_dialogue,
            inputs=[
                gen_char,
                gen_lang,
                gen_engine,
                dialogue_box,
                exaggeration_slider,
                cfg_slider,
                override_audio,
            ],
            outputs=[out_audio, gen_status],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
