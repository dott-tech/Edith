"""
ears.py - Edith listens (phase 3): microphone + speech-to-text, fully offline.

Speech recognition: Whisper (OpenAI), in its fast CPU version (faster-whisper,
int8). It runs on this laptop / the Raspberry Pi; no audio ever leaves the
computer. Download it once with tools/download_whisper.py.

How listening works ("push to talk"):
1. You press Enter on an empty line (or LISTEN_MODE = "auto": she's always listening)
2. She records from the microphone. Speech is detected by LOUDNESS: at startup
   she measures how loud the room is when nobody talks (calibrate), and
   anything clearly louder than that is speech.
3. She stops when you've been quiet for SILENCE_SECONDS, when you press Enter
   again, or after MAX_LISTEN_SECONDS.
4. Whisper turns the recording into text, which goes to the brain exactly like
   typed text.

Built not to break during the demo:
- no microphone, or a broken one? She says so once and you can still TYPE.
- MIC_NAME picks a USB/external mic by name; if it isn't plugged in she uses
  the default one instead.
- Whisper sometimes "hears" words in silence ("Thank you.", "you"): those are
  filtered out, so a cough never turns into a sentence.
- Other spellings Whisper may write for her name ("Idith", "Ee dith") are corrected to "Edith".
"""
import os
import queue
import re
import time

import numpy as np

import config

RATE = 16000                  # Whisper listens at 16,000 samples per second
BLOCK = 480                   # 30 ms of audio per block
# What Whisper tends to write when there's no real speech (from its YouTube training data)
HALLUCINATIONS = {"you", "thank you", "thank you.", "thanks for watching", "thanks for watching!", "bye.", "bye",
                  "thank you for watching", "the end.", "okay.", "uh", "um", "hmm", ".", "...", "so", "oh"}


def load_whisper(WhisperModel, model_dir):
    """Whisper on the GPU (config.WHISPER_DEVICE "auto"/"cuda"), using the CUDA libraries that
    came with PyTorch (no extra download), or on the CPU if that doesn't work."""
    if config.WHISPER_DEVICE in ("auto", "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                lib = os.path.join(os.path.dirname(torch.__file__), "lib")
                if hasattr(os, "add_dll_directory") and os.path.isdir(lib):
                    os.add_dll_directory(lib)         # (Windows: where cuBLAS / cuDNN live)
                    os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
                model = WhisperModel(str(model_dir), device="cuda", compute_type="int8")
                return model, "GPU"
        except Exception as error:
            print(f"[ears] graphics card not usable for Whisper ({str(error)[:80]}), using the CPU")
    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=max(1, (os.cpu_count() or 2) // 2))
    return model, "CPU"


def find_mic(sd, name):
    """The input device whose name contains `name` (None = the system default)."""
    if not name:
        return None
    for index, device in enumerate(sd.query_devices()):
        if name.lower() in device["name"].lower() and device["max_input_channels"] > 0:
            return index
    print(f"[ears] microphone '{name}' not found, using the default one")
    return None


class Ears:
    def __init__(self):
        self.ready = False
        self.problem = None          # why she can't listen (shown once)
        self.threshold = 0.02        # loudness that counts as speech (set by calibrate)
        self._level = 0.0            # how loud the mic is right now (for the face, phase 4)
        self.last_peak = 0.0         # the loudest moment of the last recording (0 = the mic sends nothing)
        if not config.LISTENING_ENABLED:
            self.problem = "listening is turned off in config.py"
            return
        # The best model that's fully downloaded: WHISPER_MODEL, else the smaller ones
        # (small.en is a slow 484 MB download; until it's complete she uses base.en)
        sizes = [config.WHISPER_MODEL] + [m for m in ("base.en", "tiny.en") if m != config.WHISPER_MODEL]
        model_dir = next((config.WHISPER_DIR / m for m in sizes if (config.WHISPER_DIR / m / "model.bin").exists()), None)
        if model_dir is None:
            self.problem = "no speech model yet (run: python tools/download_whisper.py)"
            return
        self.model_name = model_dir.name
        try:
            import sounddevice as sd
            from faster_whisper import WhisperModel
            self._sd = sd
            self.device = find_mic(sd, config.MIC_NAME)
            # On the graphics card if possible (measured: small.en 0.73 s a sentence on the GPU,
            # 2.75 s on the CPU), else the CPU. int8 = numbers stored as small integers: faster,
            # almost as accurate.
            self.model, self.device_name = load_whisper(WhisperModel, model_dir)
            # Some mics can't record at 16 kHz (Windows WASAPI): then record at the
            # mic's own rate and convert afterwards, instead of crashing
            # A plug-in mic often sends the voice on ONE side of a stereo signal (and the laptop's
            # array has 4 channels): record up to 2 and keep the loudest, never just "channel 1"
            info = sd.query_devices(self.device if self.device is not None else sd.default.device[0])
            self.mic_name = info["name"]
            self.channels = max(1, min(2, int(info["max_input_channels"])))
            try:
                sd.check_input_settings(device=self.device, samplerate=RATE, channels=self.channels)
                self.rate = RATE
            except Exception:
                self.rate = int(sd.query_devices(self.device if self.device is not None
                                                 else sd.default.device[0])["default_samplerate"])
            self.block = int(self.rate * 0.03)
            # (A quiet room can measure exactly 0: many laptop mics filter out noise.
            #  So "the mic sends nothing" is only reported when you TALK and nothing arrives.)
            self.calibrate()
            self.ready = True
        except Exception as error:   # no mic, driver problem...: typing still works
            self.problem = f"{type(error).__name__}: {error}"

    warning = None                   # a problem worth telling you about, but she still tries to listen

    # ---------- The microphone ----------

    def _stream(self, blocks):
        def callback(data, frames, timing, status):
            loudest = int(np.argmax(np.abs(data).max(axis=0))) if data.shape[1] > 1 else 0
            blocks.put(data[:, loudest].copy())
        return self._sd.InputStream(samplerate=self.rate, blocksize=self.block, channels=getattr(self, "channels", 1), dtype="float32",
                                    device=self.device, callback=callback)

    def calibrate(self, seconds=0.6):
        """Measure the room's background noise, so speech = clearly louder than that."""
        blocks = queue.Queue()
        with self._stream(blocks):
            time.sleep(seconds)
        audio = np.concatenate(list(blocks.queue)) if not blocks.empty() else np.zeros(self.block)
        noise = float(np.sqrt(np.mean(audio ** 2)))
        self.threshold = min(0.08, max(0.012, noise * 3.0))
        return noise

    def record(self, should_stop=lambda: False, give_up_after=None):
        """Record one thing someone says. Returns the audio (numpy array), or None if
        nobody spoke within `give_up_after` seconds (default NO_SPEECH_SECONDS)."""
        give_up_after = give_up_after or config.NO_SPEECH_SECONDS
        blocks, kept, before = queue.Queue(), [], []
        started, quiet, loud = None, 0.0, 0
        begin = time.monotonic()
        self.last_peak = 0.0
        block_seconds = self.block / self.rate
        with self._stream(blocks):
            while True:
                try:
                    block = blocks.get(timeout=1.0)
                except queue.Empty:
                    raise RuntimeError("the microphone stopped sending sound")
                level = float(np.sqrt(np.mean(block ** 2)))
                self._level = min(1.0, level * 10)
                self.last_peak = max(self.last_peak, float(np.abs(block).max()))
                if started is None:
                    before = (before + [block])[-10:]          # keep 0.3 s from just before you start
                    loud = loud + 1 if level > self.threshold else 0
                    if loud >= 2:                              # 60 ms of sound: you started talking
                        started, kept = time.monotonic(), list(before)
                    elif time.monotonic() - begin > give_up_after or should_stop():
                        self._level = 0.0
                        return None
                    continue
                kept.append(block)
                quiet = quiet + block_seconds if level < self.threshold else 0.0
                if quiet >= config.SILENCE_SECONDS or should_stop() or \
                        time.monotonic() - started > config.MAX_LISTEN_SECONDS:
                    break
        self._level = 0.0
        return self._to_16k(np.concatenate(kept))

    def _to_16k(self, audio):
        if self.rate != RATE:                      # recorded at the mic's own rate: convert to 16 kHz
            from math import gcd
            from scipy.signal import resample_poly
            step = gcd(RATE, self.rate)
            audio = resample_poly(audio, RATE // step, self.rate // step).astype(np.float32)
        return audio

    def listen_held(self, is_held):
        """Event mode: record exactly while the key is held. No "is that speech?" guessing,
        because in a loud room it's never quiet. Returns (text, seconds held)."""
        blocks, kept = queue.Queue(), []
        begin, released = time.monotonic(), None
        self.last_peak = 0.0
        with self._stream(blocks):
            while time.monotonic() - begin < config.MAX_LISTEN_SECONDS:
                try:
                    block = blocks.get(timeout=1.0)
                except queue.Empty:
                    raise RuntimeError("the microphone stopped sending sound")
                kept.append(block)
                self._level = min(1.0, float(np.sqrt(np.mean(block ** 2))) * 10)
                self.last_peak = max(self.last_peak, float(np.abs(block).max()))
                if released is None and not is_held():
                    released = time.monotonic()
                if released is not None and time.monotonic() - released >= 0.25:    # people let go a bit early
                    break
        self._level = 0.0
        audio = self._to_16k(np.concatenate(kept))
        return self.transcribe(audio) or None, len(audio) / RATE

    def level(self):
        return self._level

    # ---------- Speech -> text ----------

    def transcribe(self, audio):
        """Audio (16 kHz) -> text. Returns '' if it wasn't real speech."""
        if audio is None or len(audio) < RATE * 0.3:
            return ""
        peak = float(np.abs(audio).max())
        if peak > 0:
            audio = (audio / peak * 0.9).astype(np.float32)      # same loudness for quiet and loud voices
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=5, vad_filter=True,
            condition_on_previous_text=False,
            # a hint: these words will come up (her name is unusual)
            initial_prompt="A conversation with Edith, a friendly robot. Hi Edith!")
        parts = [s.text.strip() for s in segments if s.no_speech_prob < 0.6 and s.avg_logprob > -1.2]
        text = " ".join(p for p in parts if p).strip()
        if text.lower().strip(" !?,") in HALLUCINATIONS or text.lower() in HALLUCINATIONS:
            return ""
        return fix_name(text)

    def listen(self, should_stop=lambda: False, give_up_after=None):
        """Record + transcribe. Returns (text, seconds of speech) or (None, 0) if nothing was said."""
        audio = self.record(should_stop, give_up_after)
        if audio is None:
            return None, 0.0
        return self.transcribe(audio) or None, len(audio) / RATE


def fix_name(text):
    """'Hi Idith!' -> 'Hi Edith!' (Whisper may spell her name another way)."""
    for heard in config.HEARD_AS_NAME:
        text = re.sub(rf"\b{re.escape(heard)}\b", config.ROBOT_NAME, text, flags=re.IGNORECASE)
    return text
