"""
voice_audition.py - listen to candidate voices for Eidith and pick one.

    python tools/voice_audition.py            play all candidates, one by one
    python tools/voice_audition.py 7          play only candidate 7
    python tools/voice_audition.py --make     (re)create the sample files only

Every candidate says the same lines. The samples are also saved as .wav
files in models/voices/audition/, so you can replay them in any player.
"""
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "models" / "voices"
OUT = VOICES / "audition"

LINE = ("Wait, really? Okay okay okay, that's so cool! I literally just learned that. "
        "Did you know octopuses have three hearts? Three! That's three more than me. Ask me something else!")

# Lively Piper settings: faster (length_scale < 1) and more pitch/rhythm variation (noise)
LIVELY = dict(length_scale=0.78, noise_scale=0.85, noise_w_scale=1.0)

# (label, engine, settings)
CANDIDATES = [
    ("Piper amy - normal",                    "piper", dict(model="en_US-amy-medium")),
    ("Piper amy - fast + lively + pitch up",  "piper", dict(model="en_US-amy-medium", pitch=1.07, **LIVELY)),
    ("Piper hfc_female - normal",             "piper", dict(model="en_US-hfc_female-medium")),
    ("Piper hfc_female - fast + lively + pitch up", "piper", dict(model="en_US-hfc_female-medium", pitch=1.07, **LIVELY)),
    ("Piper VCTK p297 (American, ~20) lively", "piper", dict(model="en_GB-vctk-medium", speaker="p297", **LIVELY)),
    ("Piper VCTK p310 (American, ~21) lively", "piper", dict(model="en_GB-vctk-medium", speaker="p310", **LIVELY)),
    ("Piper VCTK p333 (American, ~19) lively", "piper", dict(model="en_GB-vctk-medium", speaker="p333", **LIVELY)),
    ("Piper VCTK p339 (American, ~21) lively", "piper", dict(model="en_GB-vctk-medium", speaker="p339", **LIVELY)),
    ("Piper VCTK p361 (American, ~19) lively", "piper", dict(model="en_GB-vctk-medium", speaker="p361", **LIVELY)),
    ("Kokoro af_heart - fast",                "kokoro", dict(voice="af_heart", speed=1.2)),
    ("Kokoro af_bella - fast",                "kokoro", dict(voice="af_bella", speed=1.2)),
    ("Kokoro af_nicole - fast",               "kokoro", dict(voice="af_nicole", speed=1.2)),
    ("Kokoro af_sky - fast",                  "kokoro", dict(voice="af_sky", speed=1.2)),
    ("Kokoro af_nova - fast",                 "kokoro", dict(voice="af_nova", speed=1.2)),
    ("Kokoro af_heart - very fast + pitch up", "kokoro", dict(voice="af_heart", speed=1.3, pitch=1.05)),
    # --- Round 2: variations of #4, a bit slower, with pauses between sentences ---
    ("#4 tuned A: a bit slower, short pauses (0.30s)", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.85, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, pause=0.30)),
    ("#4 tuned B: slower, medium pauses (0.40s)", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.88, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, pause=0.40)),
    ("#4 tuned C: like B, smoother voice (less noise)", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.88, noise_scale=0.70, noise_w_scale=0.9,
          pitch=1.07, pause=0.40)),
    ("#4 tuned D: like B, longer pauses (0.55s)", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.88, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, pause=0.55)),
    # --- Round 3: natural flow. Trim each sentence, one volume level for the
    #     whole reply, and pauses that depend on punctuation ---
    ("#4 natural E: short natural pauses", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.86, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, natural=True, pauses={"!": 0.12, "?": 0.15, ".": 0.22})),
    ("#4 natural F: slightly longer natural pauses", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.86, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, natural=True, pauses={"!": 0.18, "?": 0.22, ".": 0.30})),
    ("#4 natural G: like E, a little slower", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.90, noise_scale=0.85, noise_w_scale=1.0,
          pitch=1.07, natural=True, pauses={"!": 0.12, "?": 0.15, ".": 0.22})),
    # --- Round 4: no tape-style pitch trick (it distorts + speeds up), gentle trimming + fades ---
    ("#4 clean H: no pitch shift, natural speed", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.92, noise_scale=0.75, noise_w_scale=1.0,
          natural=True, pauses={"!": 0.15, "?": 0.18, ".": 0.25})),
    ("#4 clean I: tiny pitch up (+3%), same speed as H", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.95, noise_scale=0.75, noise_w_scale=1.0,
          pitch=1.03, natural=True, pauses={"!": 0.15, "?": 0.18, ".": 0.25})),
    ("#4 clean J: like H, smoother and calmer", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.92, noise_scale=0.6, noise_w_scale=0.8,
          natural=True, pauses={"!": 0.15, "?": 0.18, ".": 0.25})),
    # --- Round 5: blends of 24 (tiny pitch lift) and 25 (smoother) ---
    ("Blend K: 24's pitch + 25's smoothness", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.95, noise_scale=0.6, noise_w_scale=0.8,
          pitch=1.03, natural=True, pauses={"!": 0.15, "?": 0.18, ".": 0.25})),
    ("Blend L: halfway between 24 and 25", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.94, noise_scale=0.67, noise_w_scale=0.9,
          pitch=1.015, natural=True, pauses={"!": 0.15, "?": 0.18, ".": 0.25})),
    ("Blend M: like K, slightly longer pauses", "piper",
     dict(model="en_US-hfc_female-medium", length_scale=0.95, noise_scale=0.6, noise_w_scale=0.8,
          pitch=1.03, natural=True, pauses={"!": 0.18, "?": 0.22, ".": 0.30})),
    # --- Round 6: Kokoro at natural speed, for natural intonation ---
    ("Kokoro af_heart",                    "kokoro", dict(voice="af_heart", speed=1.05)),
    ("Kokoro af_bella",                    "kokoro", dict(voice="af_bella", speed=1.05)),
    ("Kokoro af_nicole",                   "kokoro", dict(voice="af_nicole", speed=1.05)),
    ("Kokoro af_sky",                      "kokoro", dict(voice="af_sky", speed=1.05)),
    ("Kokoro af_jessica",                  "kokoro", dict(voice="af_jessica", speed=1.05)),
    ("Kokoro af_river",                    "kokoro", dict(voice="af_river", speed=1.05)),
    ("Kokoro af_kore",                     "kokoro", dict(voice="af_kore", speed=1.05)),
    ("Kokoro blend: 50% heart + 50% bella", "kokoro", dict(voice="af_heart+af_bella", speed=1.05)),
    ("Kokoro blend: 50% heart + 50% sky",   "kokoro", dict(voice="af_heart+af_sky", speed=1.05)),
    # --- Round 7: variations of #36 (heart + bella) ---
    ("36 slower (0.95)",                    "kokoro", dict(voice="af_heart+af_bella", speed=0.95)),
    ("36 faster (1.15)",                    "kokoro", dict(voice="af_heart+af_bella", speed=1.15)),
    ("36 with more heart (70/30)",          "kokoro", dict(voice="af_heart+af_bella", mix=0.7, speed=1.05)),
    ("36 with more bella (30/70)",          "kokoro", dict(voice="af_heart+af_bella", mix=0.3, speed=1.05)),
    ("36 pitch up 4%, same speed",          "kokoro", dict(voice="af_heart+af_bella", speed=1.05, pitch=1.04)),
    ("36 pitch down 3%, same speed",        "kokoro", dict(voice="af_heart+af_bella", speed=1.05, pitch=0.97)),
]


def pitch_up(audio, factor):
    """Change pitch by squeezing (factor > 1) or stretching (factor < 1) the sound,
    played at the same rate. Like a tape: higher also means a little faster."""
    old = np.arange(len(audio))
    new = np.arange(0, len(audio), factor)
    return np.interp(new, old, audio).astype(np.float32)


_piper_cache, _kokoro = {}, None


def make_piper(settings):
    import json
    from piper import PiperVoice, SynthesisConfig
    name = settings["model"]
    if name not in _piper_cache:
        _piper_cache[name] = PiperVoice.load(str(VOICES / f"{name}.onnx"))
    voice = _piper_cache[name]
    speaker_id = None
    if "speaker" in settings:
        config = json.loads((VOICES / f"{name}.onnx.json").read_text(encoding="utf-8"))
        speaker_id = config["speaker_id_map"][settings["speaker"]]
    natural = settings.get("natural", False)
    syn = SynthesisConfig(speaker_id=speaker_id,
                          length_scale=settings.get("length_scale"),
                          noise_scale=settings.get("noise_scale"),
                          noise_w_scale=settings.get("noise_w_scale"),
                          normalize_audio=not natural)   # natural: one volume for everything
    if natural:
        return make_natural(voice, syn, settings["pauses"])
    chunks = list(voice.synthesize(LINE, syn_config=syn))   # one chunk per sentence
    rate = chunks[0].sample_rate
    silence = np.zeros(int(settings.get("pause", 0) * rate), dtype=np.float32)
    parts = []
    for chunk in chunks:
        parts += [chunk.audio_float_array, silence]          # a breath between sentences
    return np.concatenate(parts), rate


def trim_silence(audio, rate, threshold=0.005, fade=0.015):
    """Cut the silence at the start and end of a sentence, gently:
    a low threshold keeps soft sounds like a final 's', and a short fade
    in/out avoids clicks where the cut happens."""
    loud = np.where(np.abs(audio) > threshold * np.abs(audio).max())[0]
    if len(loud) == 0:
        return audio
    audio = audio[loud[0]:loud[-1] + 1].copy()
    n = min(int(fade * rate), len(audio) // 2)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    audio[:n] *= ramp
    audio[len(audio) - n:] *= ramp[::-1]
    return audio


def make_natural(voice, syn, pauses):
    """Speak sentence by sentence, but make it flow:
    - trim each sentence's own silence, so the pauses are exactly what we choose
    - pause length depends on how the sentence ends (! ? .)
    - set the volume once for the whole reply, so there are no jumps between sentences"""
    import re
    sentences = re.split(r"(?<=[.!?])\s+", LINE.strip())
    parts, rate = [], 22050
    for sentence in sentences:
        chunks = list(voice.synthesize(sentence, syn_config=syn))
        rate = chunks[0].sample_rate
        audio = trim_silence(np.concatenate([c.audio_float_array for c in chunks]), rate)
        pause = pauses.get(sentence[-1], pauses["."])
        parts += [audio, np.zeros(int(pause * rate), dtype=np.float32)]
    audio = np.concatenate(parts)
    return audio / np.abs(audio).max() * 0.9, rate


def make_kokoro(settings):
    global _kokoro
    from kokoro_onnx import Kokoro
    if _kokoro is None:
        _kokoro = Kokoro(str(VOICES / "kokoro-v1.0.int8.onnx"), str(VOICES / "voices-v1.0.bin"))
    voice = settings["voice"]
    if "+" in voice:
        # Blend: each voice is a "style" array of numbers; mix them into a new voice
        first, second = (_kokoro.get_voice_style(name) for name in voice.split("+"))
        mix = settings.get("mix", 0.5)              # share of the first voice
        voice = mix * first + (1 - mix) * second
    # A pitch change also changes speed (see pitch_up), so we ask Kokoro for
    # slightly slower/faster speech first, and the total speed stays the same.
    speed = settings["speed"] / settings.get("pitch", 1.0)
    return _kokoro.create(LINE, voice=voice, speed=speed, lang="en-us")


def save_wav(path, audio, rate):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def make_all(only=None):
    OUT.mkdir(exist_ok=True)
    print(f"{'#':>2}  {'gen time':>8}  {'audio':>6}  {'speed':>6}  voice")
    for number, (label, engine, settings) in enumerate(CANDIDATES, 1):
        if only and number not in only:
            continue
        start = time.perf_counter()
        audio, rate = make_piper(settings) if engine == "piper" else make_kokoro(settings)
        if settings.get("pitch", 1.0) != 1.0:
            audio = pitch_up(audio, settings["pitch"])
        took = time.perf_counter() - start
        length = len(audio) / rate
        save_wav(OUT / f"{number:02d}.wav", audio, rate)
        # "speed" = seconds of speech made per second of computing. Higher = faster.
        print(f"{number:>2}  {took:7.2f}s  {length:5.1f}s  {length / took:5.1f}x  {label}")


def play(number):
    import sounddevice as sd
    label = CANDIDATES[number - 1][0]
    with wave.open(str(OUT / f"{number:02d}.wav"), "rb") as f:
        rate = f.getframerate()
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    print(f"\n[{number}] {label}")
    sd.play(audio, rate)
    sd.wait()


if __name__ == "__main__":
    args = sys.argv[1:]
    numbers = [int(a) for a in args if a.isdigit()]
    if "--make" in args:
        make_all(only=numbers)      # e.g. --make 16 17  -> only remake those
        sys.exit()
    missing = [n for n in range(1, len(CANDIDATES) + 1) if not (OUT / f"{n:02d}.wav").exists()]
    if missing:
        make_all(only=missing)
    for n in numbers or range(1, len(CANDIDATES) + 1):
        while True:
            play(n)
            choice = input("   Enter = next, r = replay, q = quit: ").strip().lower()
            if choice != "r":
                break
        if choice == "q":
            break
