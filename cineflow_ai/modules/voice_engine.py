"""Indian Voice Cloning Engine (Bengali, Hindi, Indian English) with strict VRAM cleanup."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from config import (
    CHATTERBOX_MODEL_ID,
    INDICF5_MODEL_ID,
    INDIC_PARLER_MODEL_ID,
    VOICE_SAMPLE_RATE,
    flush_vram,
    get_paths,
)
from .preprocessor import sanitize_character_name

LANGUAGE_CODE_MAP = {
    "Bengali": "bn",
    "Hindi": "hi",
    "Indian English": "en",
}


def _generate_silence_wav(output_path: Path, duration_sec: float = 4.0) -> str:
    """Create a clean silent 24kHz mono WAV for silent reaction shots."""
    num_samples = int(duration_sec * VOICE_SAMPLE_RATE)
    silence = np.zeros(num_samples, dtype=np.float32)
    sf.write(str(output_path), silence, VOICE_SAMPLE_RATE, subtype="PCM_16")
    return str(output_path)


def _save_normalized_wav(audio: np.ndarray, orig_sr: int, output_path: Path) -> str:
    """Resample to 24kHz mono, peak-normalize, and write PCM-16 WAV."""
    import librosa

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0 if arr.shape[0] < arr.shape[-1] else -1)
    if orig_sr != VOICE_SAMPLE_RATE:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=VOICE_SAMPLE_RATE)
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak) * 0.92
    sf.write(str(output_path), arr, VOICE_SAMPLE_RATE, subtype="PCM_16")
    return str(output_path)


def _synthesize_with_indicf5(
    text: str,
    ref_voice_path: str,
    language: str,
    ref_text: str = "",
) -> tuple[np.ndarray, int]:
    """Primary engine: AI4Bharat IndicF5 zero-shot Indian voice cloning."""
    import torch
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    try:
        model = AutoModel.from_pretrained(INDICF5_MODEL_ID, trust_remote_code=True)
        model = model.to(device)
        audio = model(
            text,
            ref_audio_path=ref_voice_path,
            ref_text=ref_text or text,
        )
        if isinstance(audio, tuple):
            audio_arr, sr = audio[0], int(audio[1])
        else:
            audio_arr, sr = audio, VOICE_SAMPLE_RATE
        if hasattr(audio_arr, "detach"):
            audio_arr = audio_arr.detach().cpu().numpy()
        return np.asarray(audio_arr, dtype=np.float32), sr
    finally:
        del model
        flush_vram("voice_indicf5")


def _synthesize_with_chatterbox(
    text: str,
    ref_voice_path: str,
    language: str,
) -> tuple[np.ndarray, int]:
    """Fallback 1: Chatterbox Multilingual / English TTS with voice prompt."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lang_code = LANGUAGE_CODE_MAP.get(language, "en")
    model = None
    try:
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            wav = model.generate(text, language_id=lang_code, audio_prompt_path=ref_voice_path)
        except ImportError:
            from chatterbox.tts import ChatterboxTTS

            model = ChatterboxTTS.from_pretrained(device=device)
            wav = model.generate(text, audio_prompt_path=ref_voice_path)

        sr = int(getattr(model, "sr", VOICE_SAMPLE_RATE))
        if hasattr(wav, "detach"):
            wav = wav.squeeze().detach().cpu().numpy()
        return np.asarray(wav, dtype=np.float32), sr
    finally:
        del model
        flush_vram("voice_chatterbox")


def _synthesize_with_indic_parler(
    text: str,
    language: str,
) -> tuple[np.ndarray, int]:
    """Fallback 2: AI4Bharat Indic Parler-TTS."""
    import torch
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    try:
        from parler_tts import ParlerTTSForConditionalGeneration

        model = ParlerTTSForConditionalGeneration.from_pretrained(
            INDIC_PARLER_MODEL_ID
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(INDIC_PARLER_MODEL_ID)
        desc_tokenizer = AutoTokenizer.from_pretrained(
            model.config.text_encoder._name_or_path
        )

        description = (
            f"An expressive, natural {language} speaker delivering cinematic dialogue "
            "with clear articulation and studio-quality recording."
        )
        input_ids = desc_tokenizer(description, return_tensors="pt").input_ids.to(device)
        prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
        audio_arr = generation.cpu().numpy().squeeze()
        sr = int(model.config.sampling_rate)
        return np.asarray(audio_arr, dtype=np.float32), sr
    finally:
        del model
        flush_vram("voice_indic_parler")


def synthesize_dialogue(
    speaker_name: str,
    dialogue_text: str,
    language: str = "Bengali",
    ref_voice_path: Optional[str] = None,
    silent_duration_sec: float = 4.0,
) -> dict:
    """
    Synthesize dialogue `.wav` using ONLY the Active Speaker's saved `<char_name>_voice.wav`.
    Falls back gracefully across IndicF5 -> Chatterbox -> Indic Parler-TTS.
    """
    paths = get_paths()
    audio_dir = Path(paths["audio"])
    audio_dir.mkdir(parents=True, exist_ok=True)
    clip_id = uuid.uuid4().hex[:8]

    if not speaker_name or speaker_name == "None / Silent Reaction" or not dialogue_text.strip():
        out_wav = audio_dir / f"silent_{clip_id}.wav"
        _generate_silence_wav(out_wav, duration_sec=silent_duration_sec)
        return {
            "audio_path": str(out_wav),
            "speaker": speaker_name or "None",
            "language": language,
            "engine": "silent_track",
            "duration_sec": silent_duration_sec,
        }

    safe_speaker = sanitize_character_name(speaker_name)
    if not ref_voice_path:
        candidate = Path(paths["cast"]) / safe_speaker / f"{safe_speaker}_voice.wav"
        if candidate.is_file():
            ref_voice_path = str(candidate)

    if not ref_voice_path or not os.path.isfile(ref_voice_path):
        raise FileNotFoundError(
            f"Voice sample not found for active speaker '{speaker_name}'. "
            f"Expected at: {Path(paths['cast']) / safe_speaker / f'{safe_speaker}_voice.wav'}"
        )

    out_wav = audio_dir / f"{safe_speaker}_{LANGUAGE_CODE_MAP.get(language, 'en')}_{clip_id}.wav"
    errors: list[str] = []

    try:
        audio_arr, sr = _synthesize_with_indicf5(
            text=dialogue_text.strip(),
            ref_voice_path=ref_voice_path,
            language=language,
        )
        engine_used = "AI4Bharat IndicF5"
    except Exception as exc_f5:
        errors.append(f"IndicF5: {exc_f5}")
        try:
            audio_arr, sr = _synthesize_with_chatterbox(
                text=dialogue_text.strip(),
                ref_voice_path=ref_voice_path,
                language=language,
            )
            engine_used = "Chatterbox Multilingual"
        except Exception as exc_cb:
            errors.append(f"Chatterbox: {exc_cb}")
            try:
                audio_arr, sr = _synthesize_with_indic_parler(
                    text=dialogue_text.strip(),
                    language=language,
                )
                engine_used = "Indic Parler-TTS"
            except Exception as exc_parler:
                errors.append(f"Indic Parler-TTS: {exc_parler}")
                raise RuntimeError(
                    "All voice cloning backends failed. Errors: " + " | ".join(errors)
                ) from exc_parler

    _save_normalized_wav(audio_arr, sr, out_wav)
    info = sf.info(str(out_wav))
    flush_vram("voice_engine_complete")

    return {
        "audio_path": str(out_wav),
        "speaker": safe_speaker,
        "language": language,
        "engine": engine_used,
        "duration_sec": round(float(info.duration), 2),
    }
