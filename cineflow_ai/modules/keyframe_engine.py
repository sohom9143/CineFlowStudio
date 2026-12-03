"""Multi-LoRA Cinematic Keyframe Generator with Smart Lip-Sync Prevention Logic."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Optional

from config import FLUX_MODEL_ID, SDXL_MODEL_ID, flush_vram, get_paths
from .preprocessor import make_trigger_token, sanitize_character_name


def build_smart_lipsync_prompt(
    selected_characters: list[str],
    active_speaker: Optional[str],
    shot_type: str,
    scene_action_prompt: str,
) -> str:
    """
    Rewrite the scene prompt based on Shot Type and Active Speaker so LTX-2.3
    never confuses whose lips to animate:
      - Active Speaker faces the camera clearly.
      - Non-speaking characters are positioned in side-profile, over-the-shoulder,
        or looking at the speaker silently with closed mouths.
    """
    if not selected_characters:
        raise ValueError("Select at least one character for the scene.")

    tokens = {char: make_trigger_token(char) for char in selected_characters}
    base_scene = scene_action_prompt.strip() or "cinematic film scene, 35mm anamorphic lens, dramatic lighting"

    is_silent = not active_speaker or active_speaker == "None / Silent Reaction"

    if is_silent:
        char_clause = ", ".join(
            f"{tokens[c]} with calm closed mouth, silent attentive expression"
            for c in selected_characters
        )
        return (
            f"{shot_type}, {char_clause}, silent reaction shot, nobody speaking, "
            f"natural cinematic framing, {base_scene}"
        )

    if active_speaker not in tokens:
        tokens[active_speaker] = make_trigger_token(active_speaker)

    speaker_token = tokens[active_speaker]
    listeners = [c for c in selected_characters if c != active_speaker]
    listener_tokens = [tokens[c] for c in listeners]

    if shot_type == "Close-up on Speaker":
        if listener_tokens:
            others = ", ".join(listener_tokens)
            framing_clause = (
                f"cinematic close-up portrait of {speaker_token} facing the camera directly, "
                f"clear unobstructed face and mouth, speaking expressively; "
                f"{others} softly out of focus in the background facing away"
            )
        else:
            framing_clause = (
                f"cinematic close-up portrait of {speaker_token} facing the camera directly, "
                f"clear unobstructed face and mouth, speaking expressively"
            )

    elif shot_type == "Over-the-Shoulder (OTS)":
        if listener_tokens:
            primary_ots = listener_tokens[0]
            rest = ", ".join(listener_tokens[1:])
            rest_clause = (
                f", {rest} in side-profile listening silently with closed mouth"
                if rest
                else ""
            )
            framing_clause = (
                f"over-the-shoulder cinematic shot framed past the back and shoulder of {primary_ots} "
                f"(facing away from camera, mouth not visible), focusing sharply on {speaker_token} "
                f"facing the camera directly and speaking{rest_clause}"
            )
        else:
            framing_clause = (
                f"medium close-up of {speaker_token} facing the camera clearly and speaking"
            )

    else:  # "Group Wide Shot"
        if listener_tokens:
            listeners_clause = ", ".join(
                f"{tok} in side-profile looking toward {speaker_token} and listening silently with closed mouth"
                for tok in listener_tokens
            )
            framing_clause = (
                f"cinematic wide group shot featuring {speaker_token} facing forward toward the camera "
                f"as the active speaker, while {listeners_clause}"
            )
        else:
            framing_clause = (
                f"cinematic wide shot of {speaker_token} facing forward toward the camera and speaking"
            )

    return f"{framing_clause}, {base_scene}, photorealistic, shallow depth of field, 8k film still"


def _resolve_character_loras(selected_characters: list[str]) -> list[dict[str, str]]:
    """Locate saved .safetensors LoRA files for all selected characters."""
    paths = get_paths()
    cast_root = Path(paths["cast"])
    loras: list[dict[str, str]] = []
    for char in selected_characters:
        safe = sanitize_character_name(char)
        lora_file = cast_root / safe / f"{safe}.safetensors"
        if lora_file.is_file():
            loras.append({"name": safe, "path": str(lora_file)})
    return loras


def _load_keyframe_pipeline(use_flux: bool = True):
    """
    Load Flux.1 Dev (4-bit NF4) or SDXL (8-bit / FP16) with CPU offloading
    so peak VRAM stays safely within Google Colab's 15GB T4 limit.
    """
    import torch
    from transformers import BitsAndBytesConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if use_flux and device == "cuda":
        try:
            from diffusers import FluxPipeline, FluxTransformer2DModel

            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                FLUX_MODEL_ID,
                subfolder="transformer",
                quantization_config=nf4_config,
                torch_dtype=torch.bfloat16,
            )
            pipe = FluxPipeline.from_pretrained(
                FLUX_MODEL_ID,
                transformer=transformer,
                torch_dtype=torch.bfloat16,
            )
            pipe.enable_model_cpu_offload()
            return pipe, "flux-nf4"
        except Exception:
            flush_vram("keyframe_flux_fallback")

    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        SDXL_MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    if device == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
    return pipe, "sdxl-offload"


def generate_keyframe(
    selected_characters: list[str],
    active_speaker: Optional[str],
    shot_type: str,
    scene_action_prompt: str,
    width: int = 1024,
    height: int = 576,
    num_inference_steps: int = 28,
    guidance_scale: float = 5.5,
    seed: Optional[int] = None,
    use_flux: bool = False,
) -> dict:
    """
    Dynamically load all selected characters' LoRAs, generate a cinematic keyframe
    using the Smart Lip-Sync Prevention prompt, and strictly unload image weights.
    """
    import torch

    paths = get_paths()
    keyframes_dir = Path(paths["keyframes"])
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    smart_prompt = build_smart_lipsync_prompt(
        selected_characters=selected_characters,
        active_speaker=active_speaker,
        shot_type=shot_type,
        scene_action_prompt=scene_action_prompt,
    )
    negative_prompt = (
        "blurry, deformed face, extra limbs, distorted mouth, multiple mouths moving, "
        "watermark, text, low quality, oversaturated"
    )

    loras = _resolve_character_loras(selected_characters)
    pipe = None
    backend_used = "unknown"

    try:
        pipe, backend_used = _load_keyframe_pipeline(use_flux=use_flux)

        adapter_names: list[str] = []
        for idx, lora in enumerate(loras):
            adapter_name = f"char_{idx}_{lora['name']}"
            try:
                pipe.load_lora_weights(lora["path"], adapter_name=adapter_name)
                adapter_names.append(adapter_name)
            except Exception as exc:
                print(f"[KeyframeEngine] Warning: could not load LoRA {lora['path']}: {exc}")

        if adapter_names:
            weights = [round(0.85 / max(1, len(adapter_names) ** 0.25), 2)] * len(adapter_names)
            pipe.set_adapters(adapter_names, adapter_weights=weights)

        generator = None
        if seed is not None and seed >= 0:
            gen_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        pipe_kwargs = {
            "prompt": smart_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }
        if backend_used != "flux-nf4":
            pipe_kwargs["negative_prompt"] = negative_prompt

        result = pipe(**pipe_kwargs)
        image = result.images[0]

        out_path = keyframes_dir / f"keyframe_{uuid.uuid4().hex[:8]}.png"
        image.save(str(out_path), format="PNG")

        return {
            "keyframe_path": str(out_path),
            "smart_prompt": smart_prompt,
            "loaded_loras": [l["name"] for l in loras],
            "backend": backend_used,
        }
    finally:
        if pipe is not None:
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
        del pipe
        flush_vram("keyframe_engine_complete")
