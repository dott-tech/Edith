"""
voice.py - Eidith's voice (text-to-speech), fully offline.

Two engines, both run locally on the CPU:
- Kokoro: natural, expressive intonation. Eidith's main voice: a 50/50 blend
  of two Kokoro voices (af_heart + af_bella). Slower to generate.
- Piper: less expressive but very fast. Used as a backup, e.g. if Kokoro is
  missing or too slow on the Raspberry Pi.
If neither works (no speaker, missing files...), Eidith just keeps chatting
in text. The voice must never crash the robot.

Speed: on the laptop's CPU, Kokoro makes speech at about 0.6x real time
(3 seconds of work for 5 seconds of speech). A long reply made in one piece
meant a 3-second silence before she said anything. So a reply is cut into
chunks of whole sentences: a SHORT first chunk (VOICE_FIRST_CHUNK_CHARS, she
starts talking after about a second), then each chunk may be a bit longer than
the one before (VOICE_CHUNK_GROWTH), because it's made in a background thread
WHILE the previous one plays, and must be ready before that one ends. Only a
very long sentence is cut at a comma. Kokoro gets VOICE_THREADS CPU threads,
not all of them, so the face keeps its 30 frames per second while she talks
(measured: 6 threads is as fast as 12 on this laptop).

While talking, `is_speaking` is True and `level()` gives how loud she is
right now (0.0 to 1.0). The face (phase 4) will use these to move the mouth.
"""
import os
import queue
import re
import threading
import time

import numpy as np

import config

LEVEL_FPS = 30   # loudness is measured 30 times per second (same as the face's frame rate)


class Voice:
    def __init__(self):
        self.engine = None           # "kokoro", "piper", or None (text only)
        self.is_speaking = False
        self._levels = np.zeros(1)   # loudness of the audio playing now
        self._started = 0.0          # when the current audio started
        if not config.VOICE_ENABLED:
            return
        try:
            import sounddevice as sd
            self._sd = sd
            self._device = find_speaker(sd, config.SPEAKER_NAME)
        except Exception as error:
            print(f"[voice off] no audio output: {error}")
            return

        engines = [config.VOICE_ENGINE] + [e for e in ("kokoro", "piper") if e != config.VOICE_ENGINE]
        for name in engines:
            try:
                self._load(name)
                self.engine = name
                break
            except Exception as error:
                print(f"[voice] {name} unavailable: {error}")
        if self.engine is None:
            print("[voice off] no voice engine could be loaded, using text only")
        elif self.engine != config.VOICE_ENGINE:
            print(f"[voice] using {self.engine} as backup voice")

    # ---------- Loading ----------

    def _load(self, name):
        if name == "kokoro":
            import onnxruntime
            from kokoro_onnx import Kokoro
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = config.VOICE_THREADS or max(2, (os.cpu_count() or 4) // 2)
            session = onnxruntime.InferenceSession(str(config.KOKORO_MODEL), options,
                                                   providers=["CPUExecutionProvider"])
            self._kokoro = Kokoro.from_session(session, str(config.KOKORO_VOICES))
            first, second = (self._kokoro.get_voice_style(v) for v in config.KOKORO_BLEND)
            # Each voice is an array of numbers describing its style; mixing
            # the arrays gives a brand-new voice.
            mix = config.KOKORO_MIX
            self._style = mix * first + (1 - mix) * second
            # Warm-up: the very first run is always slow, so do it now, not mid-conversation
            # (a full sentence: a short "Hi." left the first long reply with a 1.4 s freeze)
            self._kokoro.create("Hi! I'm warming up my voice, one sentence at a time, just for you.",
                                voice=self._style, lang="en-us")
        else:
            from piper import PiperVoice, SynthesisConfig
            self._piper = PiperVoice.load(str(config.PIPER_MODEL))
            self._piper_config = SynthesisConfig(
                length_scale=config.VOICE_PITCH / config.PIPER_SPEED,
                noise_scale=config.PIPER_NOISE, noise_w_scale=0.8, normalize_audio=False)

    # ---------- Talking ----------

    def speak(self, text):
        """Say `text` out loud and wait until finished. Does nothing in text-only mode."""
        if self.engine is None:
            return
        text = clean_for_speech(text)
        if not text:
            return
        try:
            self._speak(text)
        except Exception as error:   # e.g. speaker unplugged mid-demo
            print(f"\n[voice off] {error}")
            self.engine = None
        finally:
            self.is_speaking = False

    def _speak(self, text):
        parts = make_chunks(text, config.VOICE_FIRST_CHUNK_CHARS, config.VOICE_CHUNK_GROWTH,
                            config.VOICE_CHUNK_CHARS)
        clips = queue.Queue()

        def make_clips():            # runs in the background while we play
            for part in parts:
                clips.put(self._synthesize(part))
            clips.put(None)

        threading.Thread(target=make_clips, daemon=True).start()
        self.is_speaking = True
        while (clip := clips.get()) is not None:
            audio, rate = clip
            audio = np.concatenate([audio, np.zeros(int(config.VOICE_PAUSE * rate), np.float32)])
            self._levels = loudness_per_frame(audio, rate)
            self._started = time.monotonic()
            self._sd.play(audio, rate, device=self._device, latency="high")   # a bigger buffer: no crackles
            self._sd.wait()

    def _synthesize(self, text):
        """Turn text into audio: returns (samples, sample_rate)."""
        pitch = config.VOICE_PITCH
        if self.engine == "kokoro":
            # Ask for slightly slower speech, because raising the pitch speeds it up again
            audio, rate = self._kokoro.create(text, voice=self._style, speed=config.VOICE_SPEED / pitch,
                                              lang="en-us", sentence_pause=config.VOICE_PAUSE)
        else:
            chunks = list(self._piper.synthesize(text, syn_config=self._piper_config))
            rate = chunks[0].sample_rate
            silence = np.zeros(int(config.VOICE_PAUSE * rate), np.float32)
            audio = np.concatenate([np.concatenate([c.audio_float_array, silence]) for c in chunks])
        if pitch != 1.0:
            audio = change_pitch(audio, pitch)
        peak = np.abs(audio).max()
        return (audio / peak * 0.9 if peak > 0 else audio).astype(np.float32), rate

    def level(self):
        """How loud Eidith is right now, 0.0 to 1.0 (for the mouth animation)."""
        if not self.is_speaking:
            return 0.0
        frame = int((time.monotonic() - self._started) * LEVEL_FPS)
        return float(self._levels[frame]) if frame < len(self._levels) else 0.0


# ---------- Helpers ----------

def find_speaker(sd, name):
    """Pick the output device whose name contains `name` (None = system default)."""
    if not name:
        return None
    for index, device in enumerate(sd.query_devices()):
        if name.lower() in device["name"].lower() and device["max_output_channels"] > 0:
            return index
    print(f"[voice] speaker '{name}' not found, using the default one")
    return None


def clean_for_speech(text):
    """Replies are written for reading; fix the bits that sound odd out loud."""
    text = text.replace("...", ", ").replace(".exe", " dot exe").replace("*", "")
    # Math from skills.py: "12 × 7" -> "12 times 7"
    for symbol, spoken in (("×", " times "), ("÷", " divided by "), ("^", " to the power of "),
                           ("√", " the square root of "), ("=", " equals ")):
        text = text.replace(symbol, spoken)
    for word, spoken in config.PRONUNCIATIONS.items():
        text = re.sub(rf"\b{re.escape(word)}\b", spoken, text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def split_sentences(text):
    """'Hi! How are you? I'm great.' -> ['Hi!', 'How are you?', "I'm great."]"""
    return [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]


def split_long(sentence, limit):
    """A sentence longer than `limit`: cut it after commas, colons or semicolons."""
    if len(sentence) <= limit:
        return [sentence]
    parts = []
    for piece in re.split(r"(?<=[,;:])\s+", sentence):
        if parts and len(parts[-1]) + len(piece) < limit:
            parts[-1] += " " + piece
        else:
            parts.append(piece)
    return parts


def make_chunks(text, first_chars, growth=1.4, max_chars=200):
    """Cut a reply into chunks of whole sentences: the first one short (so she starts
    talking soon), each next one up to `growth` times longer (it's made while the
    previous one plays). A short reply stays in one piece."""
    if len(text) <= first_chars:
        return [text]
    chunks, limit = [], first_chars
    for sentence in split_sentences(text):
        for piece in split_long(sentence, max(limit, 70)):
            if chunks and len(chunks[-1]) + len(piece) < limit:
                chunks[-1] += " " + piece
            else:
                if chunks:
                    limit = min(max_chars, int(max(limit, len(chunks[-1])) * growth))
                chunks.append(piece)
    return chunks


def change_pitch(audio, factor):
    """Raise (factor > 1) or lower the pitch by squeezing or stretching the sound,
    like a tape played faster or slower. (It changes the speed too, which
    _synthesize makes up for by asking for slower speech.)"""
    old = np.arange(len(audio))
    new = np.arange(0, len(audio) - 1, factor)
    return np.interp(new, old, audio).astype(np.float32)


def loudness_per_frame(audio, rate):
    """Loudness (RMS) for every 1/30 s of audio, scaled to 0..1."""
    size = max(1, rate // LEVEL_FPS)
    frames = len(audio) // size
    if frames == 0:
        return np.zeros(1)
    rms = np.sqrt((audio[:frames * size].reshape(frames, size) ** 2).mean(axis=1))
    return rms / (rms.max() or 1)
