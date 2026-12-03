"""8-bit Quantized LoRA Trainer optimized for Google Colab 15GB T4 GPU."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from config import (
    SDXL_MODEL_ID,
    TRAINING_PRESETS,
    flush_vram,
    get_paths,
)
from .preprocessor import (
    make_trigger_token,
    normalize_voice_sample,
    prepare_character_dataset,
    sanitize_character_name,
)


def get_saved_cast() -> list[dict]:
    """
    Dynamically scan Google Drive (CAST_DIR) and return all registered characters
    with their trigger tokens, LoRA paths, voice samples, and avatar thumbnails.
    """
    paths = get_paths()
    cast_root = Path(paths["cast"])
    if not cast_root.exists():
        return []

    characters: list[dict] = []
    for entry in sorted(cast_root.iterdir()):
        if not entry.is_dir():
            continue
        char_name = entry.name
        lora_path = entry / f"{char_name}.safetensors"
        voice_path = entry / f"{char_name}_voice.wav"
        avatar_path = entry / "avatar.jpg"
        meta_path = entry / "metadata.json"

        meta: dict = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        if not lora_path.is_file() and not voice_path.is_file():
            continue

        characters.append(
            {
                "name": char_name,
                "trigger_token": meta.get("trigger_token") or make_trigger_token(char_name),
                "lora_path": str(lora_path) if lora_path.is_file() else None,
                "voice_path": str(voice_path) if voice_path.is_file() else None,
                "avatar_path": str(avatar_path) if avatar_path.is_file() else None,
                "preset": meta.get("preset", "Unknown"),
                "steps": meta.get("max_train_steps", 0),
                "lora_rank": meta.get("lora_rank", 16),
                "created_at": meta.get("created_at", ""),
            }
        )
    return characters


def _load_training_samples(dataset_dir: str, resolution: int) -> list[tuple[np.ndarray, str]]:
    """Load preprocessed PNG images and their corresponding .txt captions."""
    samples: list[tuple[np.ndarray, str]] = []
    dpath = Path(dataset_dir)
    for img_file in sorted(dpath.glob("*.png")):
        txt_file = img_file.with_suffix(".txt")
        if not txt_file.is_file():
            continue
        caption = txt_file.read_text(encoding="utf-8").strip()
        with Image.open(img_file) as im:
            im_rgb = im.convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
            arr = (np.array(im_rgb, dtype=np.float32) / 127.5) - 1.0
        samples.append((arr, caption))
    if not samples:
        raise RuntimeError(f"No training image/caption pairs found in {dataset_dir}")
    return samples


def train_character_lora(
    char_name: str,
    image_paths: list[str],
    voice_path: str,
    preset_name: str = "Fast Test (500 steps)",
    progress_cb: Optional[Callable[[int, int, float, str], None]] = None,
) -> dict:
    """
    End-to-end character registration:
      1. Prepares 50/50 close-up & upper-body face dataset + trigger captions.
      2. Normalizes 10s voice sample to 24kHz mono .wav.
      3. Trains an 8-bit quantized PEFT LoRA (rank 16 or 32) with gradient checkpointing.
      4. Saves <char_name>.safetensors, <char_name>_voice.wav, avatar.jpg, metadata.json.
      5. Strictly flushes CUDA VRAM before returning.
    """
    if preset_name not in TRAINING_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Choose from {list(TRAINING_PRESETS)}")

    preset = TRAINING_PRESETS[preset_name]
    max_steps = int(preset["max_train_steps"])
    lora_rank = int(preset["lora_rank"])
    lora_alpha = int(preset["lora_alpha"])
    learning_rate = float(preset["learning_rate"])
    resolution = int(preset["resolution"])

    safe_name = sanitize_character_name(char_name)
    trigger_token = make_trigger_token(safe_name)
    paths = get_paths()
    cast_char_dir = Path(paths["cast"]) / safe_name
    cast_char_dir.mkdir(parents=True, exist_ok=True)
    lora_out_path = cast_char_dir / f"{safe_name}.safetensors"

    if progress_cb:
        progress_cb(0, max_steps, 0.0, "Preparing face dataset & normalizing voice...")

    dataset_info = prepare_character_dataset(
        char_name=safe_name,
        image_paths=image_paths,
        resolution=resolution,
    )
    voice_info = normalize_voice_sample(
        input_audio_path=voice_path,
        char_name=safe_name,
    )

    samples = _load_training_samples(dataset_info["dataset_dir"], resolution=resolution)

    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPTextModel, CLIPTextModelWithProjection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    vae = None
    unet = None
    text_encoder_1 = None
    text_encoder_2 = None
    optimizer = None

    try:
        if progress_cb:
            progress_cb(0, max_steps, 0.0, "Loading 8-bit quantized base model onto T4...")

        noise_scheduler = DDPMScheduler.from_pretrained(SDXL_MODEL_ID, subfolder="scheduler")
        tokenizer_1 = AutoTokenizer.from_pretrained(SDXL_MODEL_ID, subfolder="tokenizer")
        tokenizer_2 = AutoTokenizer.from_pretrained(SDXL_MODEL_ID, subfolder="tokenizer_2")

        text_encoder_1 = CLIPTextModel.from_pretrained(
            SDXL_MODEL_ID, subfolder="text_encoder", torch_dtype=dtype
        ).to(device)
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            SDXL_MODEL_ID, subfolder="text_encoder_2", torch_dtype=dtype
        ).to(device)
        text_encoder_1.requires_grad_(False)
        text_encoder_2.requires_grad_(False)

        vae = AutoencoderKL.from_pretrained(
            SDXL_MODEL_ID, subfolder="vae", torch_dtype=dtype
        ).to(device)
        vae.requires_grad_(False)
        vae.enable_slicing()

        # Pre-encode latents and text embeddings so VAE & text encoders can be unloaded immediately!
        cached_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for arr, caption in samples:
                pixel_values = (
                    torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
                )
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                tok1 = tokenizer_1(
                    caption,
                    padding="max_length",
                    max_length=tokenizer_1.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                tok2 = tokenizer_2(
                    caption,
                    padding="max_length",
                    max_length=tokenizer_2.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)

                out1 = text_encoder_1(tok1, output_hidden_states=True)
                out2 = text_encoder_2(tok2, output_hidden_states=True)
                prompt_embeds = torch.cat([out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1)
                pooled_embeds = out2[0]
                cached_batches.append(
                    (latents.cpu(), prompt_embeds.cpu(), pooled_embeds.cpu())
                )

        # Free VAE and Text Encoders before loading 8-bit UNet to stay well under 15GB T4 VRAM
        del vae, text_encoder_1, text_encoder_2, tokenizer_1, tokenizer_2
        vae = None
        text_encoder_1 = None
        text_encoder_2 = None
        flush_vram("cast_trainer_preencode")

        bnb_config = BitsAndBytesConfig(load_in_8bit=True) if device == "cuda" else None
        unet_kwargs = {"torch_dtype": dtype}
        if bnb_config is not None:
            unet_kwargs["quantization_config"] = bnb_config
            unet_kwargs["device_map"] = {"": 0}

        unet = UNet2DConditionModel.from_pretrained(
            SDXL_MODEL_ID, subfolder="unet", **unet_kwargs
        )
        unet.enable_gradient_checkpointing()

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        unet = get_peft_model(unet, lora_config)
        unet.train()

        trainable_params = [p for p in unet.parameters() if p.requires_grad]
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=learning_rate)
        except Exception:
            optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)

        add_time_ids = torch.tensor(
            [[resolution, resolution, 0, 0, resolution, resolution]],
            device=device,
            dtype=dtype,
        )

        num_samples = len(cached_batches)
        running_loss = 0.0

        for step in range(1, max_steps + 1):
            latents_cpu, prompt_cpu, pooled_cpu = cached_batches[(step - 1) % num_samples]
            latents = latents_cpu.to(device=device, dtype=dtype)
            prompt_embeds = prompt_cpu.to(device=device, dtype=dtype)
            pooled_embeds = pooled_cpu.to(device=device, dtype=dtype)

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={
                    "text_embeds": pooled_embeds,
                    "time_ids": add_time_ids,
                },
            ).sample

            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            loss_val = float(loss.detach().item())
            running_loss = loss_val if step == 1 else (0.9 * running_loss + 0.1 * loss_val)

            if progress_cb and (step % 10 == 0 or step == max_steps or step == 1):
                progress_cb(
                    step,
                    max_steps,
                    round(running_loss, 4),
                    f"Training {trigger_token} LoRA: step {step}/{max_steps} (loss={running_loss:.4f})",
                )

        # Save PEFT LoRA weights in diffusers-compatible safetensors format
        lora_state_dict = {
            k: v.detach().cpu().half()
            for k, v in unet.state_dict().items()
            if "lora_" in k
        }
        save_file(lora_state_dict, str(lora_out_path))

        metadata = {
            "character_name": safe_name,
            "trigger_token": trigger_token,
            "preset": preset_name,
            "max_train_steps": max_steps,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "resolution": resolution,
            "num_training_images": dataset_info["num_images"],
            "voice_sample_rate": voice_info["sample_rate"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (cast_char_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        return {
            "character_name": safe_name,
            "trigger_token": trigger_token,
            "lora_path": str(lora_out_path),
            "voice_path": voice_info["voice_path"],
            "avatar_path": dataset_info["avatar_path"],
            "steps": max_steps,
            "final_loss": round(running_loss, 4),
        }
    finally:
        del optimizer, unet, vae, text_encoder_1, text_encoder_2
        flush_vram("cast_trainer_complete")
