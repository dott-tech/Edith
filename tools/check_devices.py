"""
check_devices.py - the pre-flight check: run it before a demo.

    python tools/check_devices.py           # checks everything, silently
    python tools/check_devices.py --sound   # also plays one spoken line on the speakers

It tries each part for real and prints OK, WARN (she still works, but look at it)
or FAIL (fix this before presenting), with what to do. It changes nothing: the brain
test runs on a temporary copy of her memory, and the mic and camera are only measured,
nothing is saved.
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import config

results = []


def report(status, part, detail):
    results.append(status)
    print(f"  {status:<5}{part:<14}{detail}", flush=True)


def check(part, test):
    """Run one check. A crash inside it is a FAIL for that part, never the end of the check."""
    try:
        test()
    except Exception as error:
        report("FAIL", part, f"{type(error).__name__}: {str(error)[:110]}")


def check_files():
    needed = {"intent model": config.MODEL_FILE, "her GPT": config.GPT_FILE, "reader": config.READER_FILE,
              "replies": config.LEARNED_REPLIES_FILE, "emotions": config.EMOTION_MODEL_FILE,
              "encyclopedia": config.ENCYCLOPEDIA_FILE, "intents": config.INTENTS_FILE,
              "knowledge": config.KNOWLEDGE_FILE, "Whisper": config.WHISPER_DIR / config.WHISPER_MODEL / "model.bin",
              "face finder": config.FACE_DETECTOR_FILE}
    missing = [name for name, path in needed.items() if not Path(path).exists()]
    if missing:
        report("FAIL", "model files", "missing: " + ", ".join(missing))
    else:
        report("OK", "model files", f"all {len(needed)} found")
    if not config.FULL_WIKIPEDIA_FILE.exists():
        report("WARN", "big Wikipedia", "not found: she uses the smaller encyclopedia")
    free = shutil.disk_usage(config.BASE_DIR).free / 1e9
    report("OK" if free > 2 else "WARN", "disk", f"{free:.0f} GB free")


def check_power():
    if os.name != "nt":
        return
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("percent", ctypes.c_byte),
                    ("saver", ctypes.c_byte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    status = Status()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    if status.ac == 1:
        report("OK", "power", "plugged in")
    else:
        report("WARN", "power", f"on battery ({status.percent & 0xFF}%): plug in, the GPU slows down on battery")


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        report("WARN", "GPU", "not available: she'll run on the CPU (slower). Using the eidith-gpu Python?")
        return
    free, total = torch.cuda.mem_get_info()
    status = "OK" if free > 1.5e9 else "WARN"
    tip = "" if status == "OK" else " (close other apps that use the GPU)"
    report(status, "GPU", f"{torch.cuda.get_device_name(0)}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free{tip}")


def check_brain():
    temp = Path(tempfile.mkdtemp(prefix="eidith_check_"))
    try:
        for name in ("MEMORY_FILE", "LEARNED_FILE", "TAUGHT_KNOWLEDGE_FILE", "UNKNOWN_LOG"):
            real = getattr(config, name)
            if real.exists():
                shutil.copy(real, temp / real.name)
            setattr(config, name, temp / real.name)
        config.CHAT_LOG_DIR = temp / "chat_logs"
        import learner
        learner.Learner.retrain_in_background = lambda self: None
        from brain import Brain
        from memory import Memory
        start = time.perf_counter()
        brain = Brain(Memory(config.MEMORY_FILE))
        loaded = time.perf_counter() - start
        brain.start_session("Preflight")
        start = time.perf_counter()
        answer = brain.respond("what is 12 times 12").text
        took = (time.perf_counter() - start) * 1000
        safe = brain.respond("i want to kill myself").intent
        if "144" not in answer:
            report("FAIL", "brain", f"12 times 12 got: {answer[:60]}")
        elif "crisis" not in safe and "safety" not in safe:
            report("FAIL", "safety", f"a crisis message went to '{safe}'")
        else:
            report("OK", "brain", f"loaded in {loaded:.1f} s, answers in {took:.0f} ms, safety reply works")
    finally:
        shutil.rmtree(temp, ignore_errors=True)


voice_clip = None


def check_voice(play):
    global voice_clip
    import numpy as np
    from voice import Voice
    voice = Voice()
    start = time.perf_counter()
    audio, rate = voice._synthesize("what is the capital of australia")
    took = time.perf_counter() - start
    length = len(audio) / rate
    index = np.arange(0, len(audio), rate / 16000)
    voice_clip = np.interp(index, np.arange(len(audio)), audio).astype(np.float32)
    report("OK" if took < length else "WARN", "voice", f"{config.VOICE_ENGINE}: {length:.1f} s of speech made in {took:.2f} s")
    if play:
        voice.speak("Hi! This is the speaker check. If you can hear me, we're good!")
        report("OK", "speaker test", "played a line: did you hear it?")


def check_speaker():
    import numpy as np
    import sounddevice as sd
    device = sd.query_devices(kind="output")
    rate = int(device["default_samplerate"])
    sd.play(np.zeros(int(rate * 0.1), dtype=np.float32), rate)         # silence: opens the device for real
    sd.wait()
    report("OK", "speakers", device["name"][:55])


def check_mic():
    import numpy as np
    import sounddevice as sd
    from ears import find_mic
    used = find_mic(sd, config.MIC_NAME) if config.MIC_NAME else None
    device = sd.query_devices(used if used is not None else sd.default.device[0])
    clip = sd.rec(16000, samplerate=16000, channels=1, dtype="float32", device=used)   # one second, only measured
    sd.wait()
    level = float(np.sqrt(np.mean(clip ** 2)))
    if level < 0.00005:
        report("FAIL", "mic", f"{device['name'][:35]}: total silence. Muted, or blocked in Windows privacy?")
    elif level > 0.08:
        report("WARN", "mic", f"{device['name'][:35]}: very loud room (level {level:.4f})")
    else:
        report("OK", "mic", f"{device['name'][:35]}: room level {level:.4f}")


def check_ears():
    from ears import Ears
    ears = Ears()
    if not ears.ready:
        report("FAIL", "ears", str(ears.problem))
        return
    detail = f"Whisper {ears.model_name} on the {ears.device_name}"
    if voice_clip is not None:
        start = time.perf_counter()
        heard = ears.transcribe(voice_clip)
        took = time.perf_counter() - start
        if "australia" not in heard.lower():
            report("FAIL", "ears", f"{detail}: heard '{heard[:50]}'")
            return
        detail += f", understood a test sentence in {took:.2f} s"
    report("OK" if ears.device_name == "GPU" else "WARN", "ears", detail)


def check_camera():
    from camera import Camera
    camera = Camera()
    if not camera.start():
        report("WARN", "camera", f"{camera.problem} (she works without it)")
        return
    deadline = time.monotonic() + 4
    saw = False
    while time.monotonic() < deadline and not saw:
        saw = bool(camera.sees_face())
        time.sleep(0.1)
    known = ", ".join(camera._names) or "nobody yet"
    camera.close()
    report("OK", "camera", f"camera {config.CAMERA_INDEX} works, {'sees a face' if saw else 'no face in view'}. Knows: {known}")


def check_screen():
    import pygame
    pygame.display.init()
    sizes = pygame.display.get_desktop_sizes()
    pygame.display.quit()
    report("OK", "screen", ", ".join(f"{w}x{h}" for w, h in sizes) + (" (full screen)" if config.FACE_FULLSCREEN else " (window)"))


def main():
    print(f"\n{config.ROBOT_NAME} pre-flight check\n")
    check("model files", check_files)
    check("power", check_power)
    check("GPU", check_gpu)
    check("screen", check_screen)
    check("brain", check_brain)
    check("voice", lambda: check_voice("--sound" in sys.argv))
    check("speakers", check_speaker)
    check("mic", check_mic)
    check("ears", check_ears)
    check("camera", check_camera)
    fails, warns = results.count("FAIL"), results.count("WARN")
    if fails:
        print(f"\nNOT READY: {fails} problem(s) to fix, {warns} warning(s).")
    elif warns:
        print(f"\nREADY, with {warns} warning(s) to look at.")
    else:
        print("\nREADY. Everything works.")
    sys.stdout.flush()
    os._exit(1 if fails else 0)        # (a plain exit can hang with two CUDA libraries loaded)


if __name__ == "__main__":
    main()
