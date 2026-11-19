"""
sounds.py - Eidith's little sound effects (phase 5).

No sound files: every sound is made here with numpy, from sine waves. A note
is just  sin(2 * pi * frequency * time),  shaped by an "envelope" (a quick
fade-in and a slow fade-out) so it sounds like a soft chime and not a beep.
Mixing a quiet note one octave higher (2x the frequency) makes it brighter.

    listen_on   two notes going UP: "I'm listening"
    listen_off  two notes going DOWN: "got it"
    learned     a quick high sparkle: she learned something new
    sleep       a slow slide down, like a yawn: she's falling asleep
    wake        four notes going up (C E G C): she's awake!

They play through the same speaker as her voice (voice.py), never while she's
talking. SOUNDS = False in config.py turns them all off.

Try them:  python sounds.py
"""
import time

import numpy as np

import config

RATE = 24000       # samples per second


def note(frequency, seconds, volume=1.0):
    """One soft chime: a sine wave + a quiet octave above, with a fade-in and fade-out."""
    t = np.arange(int(RATE * seconds)) / RATE
    wave = np.sin(2 * np.pi * frequency * t) + 0.3 * np.sin(2 * np.pi * 2 * frequency * t)
    attack = np.minimum(1.0, t / 0.01)                 # 10 ms fade-in (no click)
    decay = np.exp(-t * 5 / seconds)                   # fades out like a bell
    return volume * wave * attack * decay


def slide(start, end, seconds, wobble=0.0):
    """A note that slides from one frequency to another (wobble = vibrato, for the yawn)."""
    t = np.arange(int(RATE * seconds)) / RATE
    frequency = start * (end / start) ** (t / seconds)            # an even slide, like a voice
    frequency = frequency * (1 + wobble * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(frequency) / RATE                # a changing pitch needs the summed phase
    envelope = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (seconds - t) / 0.3)
    return np.sin(phase) * envelope


def melody(notes, gap=0.0):
    """Notes one after another: [(frequency, seconds), ...] (they overlap a little = smoother)."""
    parts = [note(f, s) for f, s in notes]
    step = [int(RATE * (s * 0.6 + gap)) for _, s in notes]
    out = np.zeros(sum(step[:-1]) + len(parts[-1]))
    at = 0
    for part, move in zip(parts, step):
        out[at:at + len(part)] += part
        at += move
    return out


def make_all():
    """Every sound, as float32 arrays between -1 and 1."""
    C5, E5, G5, C6, E6, G6 = 523.3, 659.3, 784.0, 1046.5, 1318.5, 1568.0
    sounds = {
        "listen_on": melody([(G5, 0.09), (C6, 0.14)]),
        "listen_off": melody([(C6, 0.09), (G5, 0.14)]),
        "learned": melody([(E6, 0.07), (G6, 0.07), (C6 * 2, 0.18)]),
        "sleep": slide(520, 210, 1.1, wobble=0.03),
        "wake": melody([(C5, 0.1), (E5, 0.1), (G5, 0.1), (C6, 0.3)]),
    }
    return {name: (s / np.abs(s).max() * 0.9).astype(np.float32) for name, s in sounds.items()}


class Sounds:
    """Plays the effects. Pass the voice (voice.py), to use the same speaker."""

    def __init__(self, voice=None):
        self.ready = False
        if not config.SOUNDS:
            return
        self._sd = getattr(voice, "_sd", None)
        self._device = getattr(voice, "_device", None)
        if self._sd is None:
            try:
                import sounddevice as sd
                self._sd = sd
            except Exception:
                return
        self._sounds = make_all()
        self.ready = True

    def play(self, name, wait=False):
        """Play a sound. wait=True: return when it's finished (e.g. before the mic records,
        so she doesn't hear her own chime). Never crashes: sounds are just a bonus."""
        if not self.ready or name not in self._sounds:
            return
        try:
            self._sd.play(self._sounds[name] * config.SOUND_VOLUME, RATE, device=self._device)
            if wait:
                self._sd.wait()
        except Exception as error:      # speaker unplugged mid-demo...
            print(f"\n[sounds off] {error}")
            self.ready = False


if __name__ == "__main__":
    sounds = Sounds()
    if not sounds.ready:
        raise SystemExit("Sounds are off (SOUNDS in config.py) or there's no speaker.")
    for name in make_all():
        print(name)
        sounds.play(name, wait=True)
        time.sleep(0.6)
