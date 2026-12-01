"""
mic_check.py - test the microphone before a demo (phase 3).

    python tools/mic_check.py            # uses config.MIC_NAME (or the default mic)
    python tools/mic_check.py USB        # try the mic whose name contains "USB"

It shows:
1. every microphone the computer sees, and which one Edith will use
2. how loud the room is (background noise) and the level that counts as speech
3. then you talk: a live loudness bar, and what Whisper heard + how long it took
Run it in the demo room: a noisy room raises the "speech" level, and
you'll see right away if the mic is too quiet or too far away.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import config


def main():
    import sounddevice as sd
    if len(sys.argv) > 1:
        config.MIC_NAME = sys.argv[1]
    print("Microphones on this computer:")
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(f"  {index:3}  {device['name']}")
    import ears as ears_module
    ears = ears_module.Ears()
    if not ears.ready:
        print(f"\nProblem: {ears.problem}")
        return
    used = ears.device if ears.device is not None else sd.default.device[0]
    print(f"\nUsing: {sd.query_devices(used)['name']}")
    noise = ears.calibrate(1.0)
    print(f"Room noise: {noise:.4f}   speech must be louder than: {ears.threshold:.4f}")
    if ears.threshold >= 0.08:
        print("  (very noisy room! Move the mic closer to your mouth, or use push-to-talk only)")

    while True:
        answer = input("\nPress Enter and say something (or type q to quit): ")
        if answer.strip().lower() == "q":
            break
        print("Listening... (stops when you're quiet)")
        import threading
        stop = [False]

        def meter():
            while not stop[0]:
                bar = "#" * int(ears.level() * 40)
                print(f"\r  level |{bar:<40}|", end="", flush=True)
                time.sleep(0.05)

        threading.Thread(target=meter, daemon=True).start()
        audio = ears.record()
        stop[0] = True
        print()
        # the loudest moment, from 0 (nothing) to 1 (as loud as the mic can record)
        print(f"  Loudest moment: {ears.last_peak:.3f}" + (
            "  (nothing at all: muted, off or unplugged?)" if ears.last_peak < 0.001 else
            "  (very quiet: turn the mic up or move closer)" if ears.last_peak < 0.05 else
            "  (too loud, it distorts: turn the mic down)" if ears.last_peak > 0.98 else ""))
        if audio is None:
            print("  Heard nothing louder than the room. Is the mic muted, or too far away?")
            continue
        seconds = len(audio) / ears_module.RATE
        t = time.monotonic()
        text = ears.transcribe(audio)
        print(f"  {seconds:.1f}s of speech -> {text!r}   (understood in {time.monotonic() - t:.1f}s)")
        if not text:
            print("  Sound, but no words. Speak a bit louder or closer.")


if __name__ == "__main__":
    main()
