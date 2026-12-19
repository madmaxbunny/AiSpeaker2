#!/usr/bin/env python3
"""
Download local open-source Wake Word (Korean sherpa-onnx KWS) and Silero VAD ONNX models.

Usage:
    python3 ops/download_models.py --models-dir models
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)

# Official SenseVoice-Small (multilingual ko/en/zh/ja/yue int8) — recommended for Korean custom wake word
SENSE_VOICE_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
)

# Official sherpa-onnx streaming zipformer korean (alternative streaming model)
SHERPA_KO_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-zipformer-korean-2024-06-16.tar.bz2"
)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] already exists: {dest}")
        return
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "ai-speaker-model-downloader/0.2"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"[ok] {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


def _extract_int8_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {tar_path} -> {dest_dir}")
    with tarfile.open(tar_path, "r:bz2") as tf:
        for member in tf.getmembers():
            if member.isfile():
                name = Path(member.name).name
                if name.endswith((".int8.onnx", ".txt", ".model")):
                    src = tf.extractfile(member)
                    if src is not None:
                        with (dest_dir / name).open("wb") as out:
                            shutil.copyfileobj(src, out)
    try:
        tar_path.unlink()
    except OSError:
        pass


def download_sense_voice(dest_dir: Path) -> None:
    if (dest_dir / "model.int8.onnx").is_file() and (dest_dir / "tokens.txt").is_file():
        print(f"[skip] SenseVoice-Small already ready in {dest_dir}")
        return
    tar_path = dest_dir.parent / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
    download_file(SENSE_VOICE_TAR_URL, tar_path)
    _extract_int8_tar(tar_path, dest_dir)
    print(f"[ok] SenseVoice-Small int8 model ready in {dest_dir}")


def download_korean_kws(kws_dir: Path) -> None:
    tar_path = kws_dir.parent / "sherpa-onnx-streaming-zipformer-korean-2024-06-16.tar.bz2"
    download_file(SHERPA_KO_TAR_URL, tar_path)
    _extract_int8_tar(tar_path, kws_dir)
    print(f"[ok] Korean Zipformer model ready in {kws_dir}")


# Official MIT-licensed breizhn/DTLN-aec-128 ONNX models for Bluetooth neural echo cancellation
DTLN_AEC_BASE_URL = "https://huggingface.co/ChatPanel/dtln-aec-128/resolve/main"
DTLN_AEC_FILES = ("model_128_1.onnx", "model_128_2.onnx")


def download_dtln_aec(dest_dir: Path) -> None:
    for fname in DTLN_AEC_FILES:
        download_file(f"{DTLN_AEC_BASE_URL}/{fname}", dest_dir / fname)
    print(f"[ok] DTLN-AEC-128 ONNX models ready in {dest_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local Wake Word and VAD ONNX models")
    parser.add_argument("--models-dir", default="models", help="Target models directory")
    parser.add_argument(
        "--kws-source",
        choices=["sense-voice", "official-korean"],
        default="sense-voice",
        help="Local wake word model (default: sense-voice)",
    )
    parser.add_argument("--skip-vad", action="store_true", help="Skip Silero VAD download")
    parser.add_argument("--skip-kws", action="store_true", help="Skip Wake Word model download")
    parser.add_argument("--skip-aec", action="store_true", help="Skip DTLN-AEC-128 ONNX download")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if not args.skip_vad:
        download_file(SILERO_VAD_URL, models_dir / "silero_vad.onnx")
    if not args.skip_kws:
        if args.kws_source == "sense-voice":
            download_sense_voice(models_dir / "sense-voice")
        else:
            download_korean_kws(models_dir / "kws-korean")
    if not args.skip_aec:
        download_dtln_aec(models_dir / "dtln-aec-128")
    print("All requested models are ready.")


if __name__ == "__main__":
    main()
