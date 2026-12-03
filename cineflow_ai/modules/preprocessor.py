"""Automated face dataset preparation and voice sample normalization."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional

import cv2
import librosa
import numpy as np
import soundfile as sf
from PIL import Image

from config import VOICE_SAMPLE_RATE, flush_vram, get_paths


def sanitize_character_name(char_name: str) -> str:
    """Normalize a character name into a filesystem-safe identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", char_name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Character name must contain alphanumeric characters.")
    return cleaned


def make_trigger_token(char_name: str) -> str:
    """Create a unique uppercase trigger token (e.g., NEEL_FACE, ROHINI_BABA_FACE)."""
    safe = sanitize_character_name(char_name).upper()
    if safe.endswith("_FACE"):
        return safe
    return f"{safe}_FACE"


def _load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
    return detector


def _detect_primary_face(
    img_bgr: np.ndarray, detector: cv2.CascadeClassifier
) -> Optional[tuple[int, int, int, int]]:
    """Return the largest detected face bounding box (x, y, w, h), or None."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
    )
    if len(faces) == 0:
        return None
    # Select the largest face by area
    x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    return int(x), int(y), int(w), int(h)


def _crop_square_with_padding(
    img_rgb: np.ndarray,
    face_box: Optional[tuple[int, int, int, int]],
    framing: str,
) -> np.ndarray:
    """Crop a square region around the face for either tight close-up or upper-body framing."""
    height, width = img_rgb.shape[:2]
    if face_box is None:
        # Fallback: center-upper square crop
        side = min(height, width)
        if framing == "closeup":
            side = int(side * 0.7)
        cx = width // 2
        cy = int(height * (0.42 if framing == "closeup" else 0.48))
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(width, x1 + side)
        y2 = min(height, y1 + side)
        return img_rgb[y1:y2, x1:x2]

    fx, fy, fw, fh = face_box
    cx = fx + fw / 2.0
    if framing == "closeup":
        # Tight face close-up (~1.65x face size)
        side = max(fw, fh) * 1.65
        cy = fy + fh * 0.48
    else:
        # Upper-body / medium shot (~3.2x face size, shifted downward for shoulders)
        side = max(fw, fh) * 3.2
        cy = fy + fh * 0.95

    side = min(side, float(min(width, height)))
    half = side / 2.0

    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = int(round(cx + half))
    y2 = int(round(cy + half))

    # Clamp inside image bounds while preserving square aspect where possible
    if x1 < 0:
        x2 = min(width, x2 - x1)
        x1 = 0
    if y1 < 0:
        y2 = min(height, y2 - y1)
        y1 = 0
    if x2 > width:
        x1 = max(0, x1 - (x2 - width))
        x2 = width
    if y2 > height:
        y1 = max(0, y1 - (y2 - height))
        y2 = height

    return img_rgb[y1:y2, x1:x2]


def _describe_background_and_lighting(img_rgb: np.ndarray, framing: str) -> str:
    """
    Analyze image luminance, color temperature, and edge density to generate
    a caption describing ONLY lighting, framing, and background — never facial traits.
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mean_v = float(np.mean(hsv[:, :, 2])) / 255.0
    std_v = float(np.std(hsv[:, :, 2])) / 255.0

    r_mean = float(np.mean(img_rgb[:, :, 0]))
    b_mean = float(np.mean(img_rgb[:, :, 2]))

    if mean_v < 0.32:
        lighting = "low-key moody cinematic lighting, soft shadows"
    elif mean_v > 0.68:
        lighting = "bright soft daylight, even illumination"
    else:
        lighting = "natural balanced studio lighting"

    if r_mean - b_mean > 18:
        tone = "warm golden color grading"
    elif b_mean - r_mean > 18:
        tone = "cool cinematic color tone"
    else:
        tone = "neutral natural color balance"

    if std_v > 0.24:
        contrast = "high contrast, dramatic depth"
    else:
        contrast = "soft contrast, clean background"

    shot_desc = (
        "tight close-up portrait framing, shallow depth of field, softly blurred background"
        if framing == "closeup"
        else "medium upper-body framing, cinematic composition, out-of-focus environment"
    )
    return f"{shot_desc}, {lighting}, {tone}, {contrast}, 35mm film still"


def prepare_character_dataset(
    char_name: str,
    image_paths: Iterable[str],
    resolution: int = 512,
    target_dir: Optional[str] = None,
) -> dict:
    """
    Detect faces, create a 50/50 split of tight face close-ups and upper-body medium shots,
    resize to `resolution x resolution`, and write trigger-bound `.txt` captions.
    """
    if resolution not in (512, 1024):
        raise ValueError("Resolution must be 512 or 1024.")

    safe_name = sanitize_character_name(char_name)
    trigger = make_trigger_token(safe_name)
    paths = get_paths()
    dataset_dir = Path(target_dir or os.path.join(paths["datasets"], safe_name))
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous dataset files so stale crops don't leak into training
    for old_file in dataset_dir.glob("*"):
        if old_file.is_file():
            old_file.unlink()

    valid_images = [p for p in image_paths if p and os.path.isfile(p)]
    if not valid_images:
        raise ValueError("No valid reference face images provided.")

    detector = _load_face_detector()
    processed_items: list[dict[str, str]] = []
    avatar_candidate: Optional[Image.Image] = None

    for idx, img_path in enumerate(valid_images):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        face_box = _detect_primary_face(img_bgr, detector)

        # Alternate 50% tight face close-ups, 50% upper-body/medium shots
        framing = "closeup" if (idx % 2 == 0) else "medium"
        cropped = _crop_square_with_padding(img_rgb, face_box, framing=framing)
        if cropped.size == 0:
            continue

        pil_img = Image.fromarray(cropped).resize(
            (resolution, resolution), Image.Resampling.LANCZOS
        )

        if avatar_candidate is None and framing == "closeup":
            avatar_candidate = pil_img.copy()

        stem = f"{safe_name}_{idx:03d}_{framing}"
        out_img_path = dataset_dir / f"{stem}.png"
        out_txt_path = dataset_dir / f"{stem}.txt"

        pil_img.save(out_img_path, format="PNG")
        bg_lighting_caption = _describe_background_and_lighting(cropped, framing=framing)
        caption = f"photo of {trigger}, {bg_lighting_caption}"
        out_txt_path.write_text(caption, encoding="utf-8")

        processed_items.append(
            {
                "image": str(out_img_path),
                "caption_file": str(out_txt_path),
                "caption": caption,
                "framing": framing,
            }
        )

    if not processed_items:
        raise RuntimeError("Failed to process any valid face images from the upload.")

    # Save an avatar thumbnail in the character's cast folder
    cast_char_dir = Path(paths["cast"]) / safe_name
    cast_char_dir.mkdir(parents=True, exist_ok=True)
    avatar_path = cast_char_dir / "avatar.jpg"
    if avatar_candidate is None:
        avatar_candidate = Image.open(processed_items[0]["image"])
    avatar_candidate.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS).save(
        avatar_path, format="JPEG", quality=92
    )

    flush_vram("preprocessor")
    return {
        "character_name": safe_name,
        "trigger_token": trigger,
        "dataset_dir": str(dataset_dir),
        "avatar_path": str(avatar_path),
        "num_images": len(processed_items),
        "resolution": resolution,
        "items": processed_items,
    }


def normalize_voice_sample(
    input_audio_path: str,
    char_name: str,
    output_audio_path: Optional[str] = None,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 20.0,
) -> dict:
    """
    Validate and normalize an uploaded reference voice sample into a clean
    24kHz mono PCM-16 .wav file stored in the character's cast directory.
    """
    if not input_audio_path or not os.path.isfile(input_audio_path):
        raise ValueError("A valid reference voice audio file is required.")

    safe_name = sanitize_character_name(char_name)
    paths = get_paths()
    cast_char_dir = Path(paths["cast"]) / safe_name
    cast_char_dir.mkdir(parents=True, exist_ok=True)

    target_wav = Path(
        output_audio_path or (cast_char_dir / f"{safe_name}_voice.wav")
    )

    # Load as mono float32 at 24kHz
    audio, sr = librosa.load(input_audio_path, sr=VOICE_SAMPLE_RATE, mono=True)
    # Trim leading/trailing silence
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=28)
    if len(audio_trimmed) == 0:
        raise ValueError("Uploaded voice sample contains only silence.")

    duration = float(len(audio_trimmed)) / float(VOICE_SAMPLE_RATE)
    if duration < min_duration_sec:
        raise ValueError(
            f"Voice sample is too short ({duration:.1f}s). Please upload at least {min_duration_sec:.0f}s of clear speech."
        )

    if duration > max_duration_sec:
        audio_trimmed = audio_trimmed[: int(max_duration_sec * VOICE_SAMPLE_RATE)]
        duration = max_duration_sec

    # Peak normalize to -1 dBFS (~0.891)
    peak = float(np.max(np.abs(audio_trimmed)))
    if peak > 0:
        audio_trimmed = (audio_trimmed / peak) * 0.891

    sf.write(str(target_wav), audio_trimmed, VOICE_SAMPLE_RATE, subtype="PCM_16")
    return {
        "voice_path": str(target_wav),
        "sample_rate": VOICE_SAMPLE_RATE,
        "channels": 1,
        "duration_sec": round(duration, 2),
    }
