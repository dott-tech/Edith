"""
download_whisper.py - one-time download of Eidith's speech recognizer (phase 3).

    python tools/download_whisper.py            # the model in config.WHISPER_MODEL
    python tools/download_whisper.py small.en   # another size

Whisper (OpenAI, MIT license), converted for CPU by the faster-whisper
project (Systran, on Hugging Face). Sizes, English-only versions:
    tiny.en   ~75 MB   fastest, makes more mistakes
    base.en   ~145 MB  good balance: the default (fine on the Raspberry Pi 5)
    small.en  ~480 MB  more accurate, ~3x slower

Saved to models/whisper/<size>/, so Eidith never needs the internet to listen.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def main():
    from faster_whisper import download_model
    size = sys.argv[1] if len(sys.argv) > 1 else config.WHISPER_MODEL
    target = config.WHISPER_DIR / size
    if (target / "model.bin").exists():
        print(f"Already have {size} in {target}")
        return
    print(f"Downloading Whisper {size} to {target} ...")
    start = time.time()
    download_model(size, output_dir=str(target))
    mb = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1e6
    print(f"Done: {mb:.0f} MB in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
