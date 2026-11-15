"""
download_voices.py - download Eidith's voice files (one time, needs internet).

    python tools/download_voices.py

After this, the voice works completely offline. Files go to models/voices/
(about 180 MB) and are not stored in git because they're big.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/hfc_female/medium/"

FILES = {
    config.KOKORO_MODEL: KOKORO + "kokoro-v1.0.int8.onnx",
    config.KOKORO_VOICES: KOKORO + "voices-v1.0.bin",
    config.PIPER_MODEL: PIPER + "en_US-hfc_female-medium.onnx",
    config.PIPER_MODEL.with_suffix(".onnx.json"): PIPER + "en_US-hfc_female-medium.onnx.json",
}


def main():
    config.VOICES_DIR.mkdir(parents=True, exist_ok=True)
    for path, url in FILES.items():
        if path.exists():
            print(f"already have {path.name}")
            continue
        print(f"downloading {path.name} ...")
        temp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, temp)   # download to a temp name first,
        temp.replace(path)                      # so a broken download never looks finished
        print(f"   done ({path.stat().st_size / 1e6:.0f} MB)")
    print("All voice files ready.")


if __name__ == "__main__":
    main()
