"""
voice_tuner.py - tune Eidith's voice live. Change a setting, hear it right away.

    python tools/voice_tuner.py            Kokoro (heart + bella blend, voice #36)
    python tools/voice_tuner.py piper      Piper (hfc_female, blend #26)
    python tools/voice_tuner.py "speed 1.1 / pitch 1.05"    start with these settings

Commands (type, then press Enter). Several at once: separate them with /
    speed 1.0       speaking speed: higher = faster
    pitch 1.02      1.0 = no change, above = higher, below = lower (speed stays the same)
    pause 0.25      pause between sentences, in seconds
    mix 0.6         Kokoro only: share of af_heart in the blend (the rest is af_bella)
    noise 0.7       Piper only: expressiveness (higher = livelier, lower = smoother)
    line hi there   try your own sentence
    show            print the current settings
    (empty Enter)   replay
    q               quit and print the settings to copy into config.py

Example:  speed 1.1 / pitch 1.05 / line hey, what's going on?
"""
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_audition as va

ARGS = [a for a in sys.argv[1:] if a != "piper"]
ENGINE = "piper" if "piper" in sys.argv[1:] else "kokoro"

if ENGINE == "kokoro":
    from kokoro_onnx import Kokoro
    kokoro = Kokoro(str(va.VOICES / "kokoro-v1.0.int8.onnx"), str(va.VOICES / "voices-v1.0.bin"))
    heart, bella = kokoro.get_voice_style("af_heart"), kokoro.get_voice_style("af_bella")
    settings = {"speed": 1.05, "pitch": 1.0, "pause": 0.25, "mix": 0.5}
else:
    from piper import PiperVoice, SynthesisConfig
    piper_voice = PiperVoice.load(str(va.VOICES / "en_US-hfc_female-medium.onnx"))
    settings = {"speed": 1.05, "pitch": 1.03, "pause": 0.25, "noise": 0.6}

line = va.LINE


def render():
    pitch = settings["pitch"]
    if ENGINE == "kokoro":
        style = settings["mix"] * heart + (1 - settings["mix"]) * bella
        audio, rate = kokoro.create(line, voice=style, speed=settings["speed"] / pitch,
                                    lang="en-us", sentence_pause=settings["pause"])
    else:
        # Piper's length_scale is "how long", so speed 1.05 -> length_scale 1/1.05
        syn = SynthesisConfig(length_scale=pitch / settings["speed"], noise_scale=settings["noise"],
                              noise_w_scale=0.8, normalize_audio=False)
        p = settings["pause"]
        va.LINE = line
        audio, rate = va.make_natural(piper_voice, syn, {"!": p * 0.6, "?": p * 0.72, ".": p})
    if pitch != 1.0:
        audio = va.pitch_up(audio, pitch)
    return audio, rate


def show():
    print(f"   [{ENGINE}]  " + "  ".join(f"{k}={v}" for k, v in settings.items()))
    print(f"   line: {line}")


def apply(text):
    """Apply one line of commands, e.g. 'speed <1.1> / pitch 1.05'.
    Returns False if the user wants to quit."""
    global line
    for command in text.split("/"):
        command = command.replace("<", "").replace(">", "").strip()
        if not command:
            continue
        if command == "q":
            return False
        if command == "show":
            continue
        if command.startswith("line "):
            line = command[5:].strip()
            continue
        parts = command.split()
        if len(parts) == 2 and parts[0] in settings:
            try:
                settings[parts[0]] = float(parts[1])
            except ValueError:
                print(f"   '{command}': that needs a number, like: speed 0.95")
        else:
            print(f"   '{command}': unknown. Try: " + ", ".join(f"{k} 1.0" for k in settings) + ", line hi, q")
    show()
    return True


print(__doc__)
apply(" / ".join(ARGS))
while True:
    print("   (making audio...)", end="\r")
    audio, rate = render()
    sd.play(audio, rate)
    sd.wait()
    if not apply(input("> ")):
        print("\nFinal settings:")
        show()
        break
