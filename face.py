"""
face.py - Eidith's face (phase 4): two glowing eyes and a mouth, drawn with pygame.

Everything is drawn from simple shapes (rounded rectangles, ellipses, lines),
30 times a second. No image files.

How it moves:
- the MOUTH opens with voice.level(): how loud her voice is right now (0..1)
- the EYES blink every few seconds and look around when she's idle
- EXPRESSIONS (happy, sad, surprised, thinking, listening...) are a few numbers
  each (eye width/height, how much to carve the eyes, mouth curve). The face
  moves smoothly from the current numbers to the new ones, so every change of
  expression is an animation for free.

It runs in its own thread, so the conversation loop in main.py doesn't change:
main.py only tells it "she's saying this", "she's listening", "she's thinking".
If pygame is missing or there's no screen, `ready` is False and every method
does nothing: Eidith works exactly as before, just without a face.

Try it on its own:  python face.py   (shows every expression with a fake voice)
"""
import math
import random
import re
import threading
import time

import config

try:
    import pygame
except ImportError:
    pygame = None

BLACK = (0, 0, 0)

# Each expression is a few numbers. The face slides smoothly towards them.
#   width/height: eye size (1.0 = normal)    happy: carve the bottom -> ^ ^ eyes
#   sad: carve the outer top corners (droopy) angry: carve the inner top corners (frowning)
#   round: 1 = circle eyes (surprise)         heart: 1 = heart eyes (love)
#   wink: close the right eye                 blush: pink cheeks
#   bounce: eyes hop up and down (excited)    o: small round "o" mouth (surprise)
#   smile: mouth curve (+1 smile, -1 frown)   look_x/look_y: where the eyes look (-1..1)
NEUTRAL = dict(width=1.0, height=1.0, happy=0.0, sad=0.0, angry=0.0, round=0.0, heart=0.0, wink=0.0,
               blush=0.0, bounce=0.0, o=0.0, smile=0.25, look_x=0.0, look_y=0.0)
EXPRESSIONS = {
    "neutral":   {},
    "happy":     dict(width=1.05, height=0.95, happy=1.0, smile=1.0),
    "shy":       dict(width=1.05, height=0.95, happy=1.0, smile=0.8, blush=1.0, look_y=0.3),   # compliments
    "wink":      dict(width=1.05, happy=0.6, wink=1.0, smile=1.0),                            # jokes, teasing
    "excited":   dict(width=1.15, height=1.15, round=0.6, bounce=1.0, smile=1.0),             # good news
    "love":      dict(width=1.1, height=1.1, heart=1.0, blush=1.0, smile=1.0),                # "I love you"
    "sad":       dict(height=0.85, sad=1.0, smile=-0.7, look_y=0.35),
    "angry":     dict(height=0.8, angry=1.0, smile=-0.5),                                     # insults
    "surprised": dict(width=0.85, height=1.2, round=1.0, smile=0.0, o=1.0),
    "thinking":  dict(height=0.75, smile=-0.1, look_x=0.6, look_y=-0.6),
    "listening": dict(width=1.1, height=1.1, smile=0.35),
    "sleepy":    dict(height=0.06, width=1.1, smile=0.1, look_y=0.5),   # sleep mode (phase 5): eyes shut
}
PINK = (255, 90, 160)
WHITE = (255, 255, 255)

# Which expression goes with a reply (the intent she answered, or the reply's mood)
HAPPY_INTENTS = {"laugh", "thanks", "greeting", "mood_good", "friendship", "me_too", "creator", "robot_favorites",
                 "good_night", "robot_goals", "play_game"}
EXCITED_INTENTS = {"good_news", "occasions"}
WINK_INTENTS = {"joke", "teasing"}
SAD_INTENTS = {"mood_bad", "crisis", "my_fault", "health", "lonely"}
LOVE = re.compile(r"\b(?:love|luv)\s+(?:you|u)\b|\bi\s+love\s+eidith\b", re.IGNORECASE)
THINKING_INTENTS = {"math", "riddle", "quiz", "why_question", "how_i_work", "confused"}
FACT_SOURCES = {"encyclopedia", "knowledge"}
SURPRISE = re.compile(r"^\W*(?:whoa|woah|wow|oh wow|no way|really\?|what\?!|ooh)\b", re.IGNORECASE)


def expression_for(intent=None, source=None, feeling="neutral", text="", heard=""):
    """Pick a face for what she's about to say (`heard` = what the person said)."""
    if source in ("fallback", "asking") or intent in THINKING_INTENTS:
        return "thinking"           # she didn't understand, or is working something out
    if intent in SAD_INTENTS:
        return "sad"                # sympathy
    if intent == "insult":
        return "angry"              # a little annoyed (her words stay polite)
    if intent in ("compliment", "friendship") and LOVE.search(heard):
        return "love"
    if intent == "compliment":
        return "shy"                # blushing
    if intent in WINK_INTENTS:
        return "wink"
    if intent in EXCITED_INTENTS:
        return "excited"
    if SURPRISE.search(text):
        return "surprised"
    if source in FACT_SOURCES:
        return "neutral"            # facts have no mood ("the second largest planet" isn't sad)
    if intent in HAPPY_INTENTS or feeling == "positive":
        return "happy"
    if feeling == "negative":
        return "sad"
    return "neutral"


def wrap(font, text, width):
    """Cut text into lines that fit `width` pixels."""
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if font.size(test)[0] <= width or not line:
            line = test
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


class Face:
    def __init__(self, level=lambda: 0.0):
        self.level = level              # voice.level: how loud she is right now (0..1)
        self.look = lambda: None        # camera.look (phase 6): where your face is, or None
        self.ready = False
        self.problem = None
        self.expression = "neutral"
        self.until = 0.0                # when the expression goes back to neutral
        self.listening = False
        self.thinking = False
        self.sleeping = False           # phase 5: eyes shut, slow breathing, z z z
        self.said = ""                  # subtitles
        self.heard = ""
        self.on_quit = lambda: None     # main.py: window closed / Esc
        self.on_talk = lambda: None     # main.py: space bar = push to talk
        self._now = dict(NEUTRAL)       # current numbers (they slide towards the target)
        self._mouth = 0.0               # smoothed mouth opening
        self._last_mouth = 0.0
        self._glow = 1.0                # glow brightness (breathing)
        self._blink_at = time.monotonic() + 2
        self._look_at = time.monotonic() + 3
        self._idle_look = (0.0, 0.0)
        self._started = threading.Event()
        self._stop = False

    # ---------- What main.py calls ----------

    def start(self, on_quit=None, on_talk=None):
        """Open the window in its own thread. Returns True if the face is showing."""
        if not config.FACE_ENABLED:
            self.problem = "FACE_ENABLED is False in config.py"
            return False
        if pygame is None:
            self.problem = "pygame is not installed (pip install pygame-ce)"
            return False
        self.on_quit = on_quit or self.on_quit
        self.on_talk = on_talk or self.on_talk
        threading.Thread(target=self._run, daemon=True).start()
        self._started.wait(timeout=5)
        return self.ready

    def show(self, text, expression="neutral"):
        """She's about to say `text` with this expression."""
        self.said, self.thinking = text, False
        self.expression = expression
        self.until = math.inf           # hold it while she talks...

    def done_talking(self):
        self.until = time.monotonic() + config.FACE_HOLD_SECONDS    # ...then a little longer

    def you_said(self, text):
        self.heard = text

    def set_listening(self, on):
        self.listening = on

    def set_thinking(self, on=True):
        self.thinking = on

    def set_sleeping(self, on):
        """Sleep mode: eyes close, she breathes slowly, little z's float up. Waking up = eyes open."""
        self.sleeping = on
        if on:
            self.said, self.heard, self.listening, self.thinking = "", "", False, False
            self._fell_asleep = time.monotonic()

    def close(self):
        self._stop = True

    # ---------- The window (runs in its own thread) ----------

    def _run(self):
        try:
            pygame.init()
            flags = pygame.FULLSCREEN if config.FACE_FULLSCREEN else 0
            screen = pygame.display.set_mode(config.FACE_SIZE, flags)
            pygame.display.set_caption(config.ROBOT_NAME)
            pygame.mouse.set_visible(not config.FACE_FULLSCREEN)
            clock = pygame.time.Clock()
            self.ready = True
        except Exception as error:      # no screen (e.g. over SSH), driver problem...
            self.problem = str(error)
            self._started.set()
            return
        self._started.set()
        try:
            while not self._stop:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        self.on_quit()
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        self.on_talk()
                    elif event.type == pygame.KEYDOWN and self.sleeping and event.key != pygame.K_F11:
                        self.on_talk()          # asleep: any key wakes her
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                        pygame.display.toggle_fullscreen()
                self.draw(screen, time.monotonic())
                pygame.display.flip()
                clock.tick(config.FACE_FPS)
        except Exception as error:      # never let the face crash the demo
            print(f"\n[face off] {error}")
        finally:
            self.ready = False
            pygame.quit()

    # ---------- Drawing one frame ----------

    def _target(self, now):
        """The numbers the face should move towards right now."""
        if self.sleeping:
            name = "sleepy"
        elif self.listening:
            name = "listening"
        elif self.thinking:
            name = "thinking"
        elif now < self.until:
            name = self.expression
        else:
            name = "neutral"
        target = dict(NEUTRAL, **EXPRESSIONS[name])
        seen = None if self.sleeping else self.look()
        if seen and name in ("neutral", "listening", "happy", "excited", "shy", "surprised", "sad"):
            target["look_x"], target["look_y"] = seen   # phase 6: she looks at you
        elif name == "neutral":         # idle: look around now and then
            if now > self._look_at:
                self._idle_look = random.choice([(0, 0), (0, 0), (-0.5, 0.1), (0.5, 0.1), (-0.3, -0.3), (0.3, -0.3)])
                self._look_at = now + random.uniform(2, 5)
            target["look_x"], target["look_y"] = self._idle_look
        return target

    def _blink(self, now):
        """1.0 = eyes open, 0.0 = closed. A blink takes 0.15 s, every 2-6 s."""
        t = now - self._blink_at
        if t > 0.15:
            self._blink_at = now + random.uniform(2, 6)
        if 0 <= t <= 0.15:
            return abs(t - 0.075) / 0.075
        return 1.0

    def draw(self, screen, now):
        width, height = screen.get_size()
        target = self._target(now)
        for key in self._now:           # slide 20% of the way each frame: smooth animation
            self._now[key] += (target[key] - self._now[key]) * 0.2
        f = self._now
        loud = self.level()
        self._last_mouth = self._mouth
        self._mouth += (loud - self._mouth) * 0.5

        screen.fill(BLACK)
        size = min(width, height * 1.6)
        breath = math.sin(now * 2 * math.pi / (7 if self.sleeping else 4))   # a slow "breath" (slower asleep)
        self._glow = 1.0 + 0.35 * breath                           # the glow gets brighter and dimmer
        eye_w = size * 0.17 * f["width"]
        blink = 1.0 if self.sleeping else self._blink(now)            # no blinking with closed eyes
        eye_h = size * 0.24 * f["height"] * blink * (1 + 0.015 * breath)
        eye_y = height * 0.40 - loud * size * 0.012                # eyes bounce a little as she talks
        eye_y -= f["bounce"] * abs(math.sin(now * 7)) * size * 0.025   # excited: hop hop hop
        shift_x, shift_y = f["look_x"] * size * 0.04, f["look_y"] * size * 0.03
        # Two passes: first the soft glow (see-through, on its own layer), then the solid shapes on top
        glow = pygame.Surface((width, height), pygame.SRCALPHA)
        for layer in (glow, screen):
            for side in (-1, 1):                                   # left eye, then right eye
                center = (width / 2 + side * size * 0.2 + shift_x, eye_y + shift_y)
                h = eye_h * (1 - 0.93 * f["wink"]) if side > 0 else eye_h   # wink: the right eye closes
                self._eye(layer, center, eye_w, max(h, 3), side, f)
            self._draw_mouth(layer, (width / 2 + shift_x * 0.5, height * 0.66), size, f)
            if layer is glow:
                screen.blit(glow, (0, 0))
        if f["blush"] > 0.02:            # pink cheeks, see-through, drawn last so nothing covers them
            cheeks = pygame.Surface((width, height), pygame.SRCALPHA)
            for side in (-1, 1):
                cheek = pygame.Rect(0, 0, eye_w * 0.9, eye_w * 0.4)
                cheek.center = (width / 2 + side * size * 0.27 + shift_x, eye_y + size * 0.17)
                pygame.draw.ellipse(cheeks, (*PINK, int(160 * f["blush"])), cheek)
            screen.blit(cheeks, (0, 0))
        if self.sleeping:
            self._zzz(screen, width, height, now)
        if config.FACE_SUBTITLES:
            self._subtitles(screen, width, height)

    def _zzz(self, screen, width, height, now):
        """Little z's that float up from beside her head, grow, and fade (one every 1.2 s)."""
        if not hasattr(self, "_z_font"):
            self._z_font = pygame.font.Font(None, max(24, height // 9))
        asleep = now - getattr(self, "_fell_asleep", now)
        for i in range(3):
            t = (asleep - i * 1.2) % 3.6 / 3.6           # 0 -> 1: this z's life
            if asleep < i * 1.2 + 1.0:                    # the first z's appear one by one
                continue
            image = self._z_font.render("z", True, config.FACE_COLOR)
            image = pygame.transform.rotozoom(image, 15, 0.6 + t * 0.9)
            image.set_alpha(int(255 * math.sin(math.pi * t)))      # fade in, then out
            x = width * 0.72 + math.sin(t * 5) * 12 + t * width * 0.06
            y = height * 0.38 - t * height * 0.3
            screen.blit(image, (x, y))

    def _eye(self, layer, center, w, h, side, f):
        """One eye on `layer` (the glow layer or the screen)."""
        x, y = center
        rect = pygame.Rect(0, 0, w, h)
        rect.center = (x, y)
        radius = int(min(w, h) * (0.3 + 0.2 * f["round"]))
        if f["heart"] > 0.5:             # love: heart-shaped eyes instead
            self._heart(layer, rect)
            return
        if layer.get_flags() & pygame.SRCALPHA:                   # glow: bigger, see-through copies
            for grow, alpha in ((20, 25), (10, 45)):
                alpha = min(255, int(alpha * self._glow))         # breathing
                pygame.draw.rect(layer, (*config.FACE_COLOR, alpha), rect.inflate(grow, grow), border_radius=radius + grow)
            erase = (0, 0, 0, 0)
        else:
            if f["round"] > 0.5:
                pygame.draw.ellipse(layer, config.FACE_COLOR, rect)
            else:
                pygame.draw.rect(layer, config.FACE_COLOR, rect, border_radius=radius)
            if h > w * 0.5 and f["happy"] < 0.3:   # shine: a little white light in the eye (looks alive)
                pygame.draw.circle(layer, WHITE, (rect.left + w * 0.3, rect.top + h * 0.24), max(2, w * 0.1))
                pygame.draw.circle(layer, WHITE, (rect.left + w * 0.52, rect.top + h * 0.36), max(1, w * 0.045))
            erase = BLACK
        if f["happy"] > 0.02:            # a black ellipse eats the bottom: the eye becomes a ^ arch
            carve = pygame.Rect(0, 0, w * 1.25, h * 1.3)
            carve.midtop = (x, rect.bottom + 12 - f["happy"] * h * 0.85)
            pygame.draw.ellipse(layer, erase, carve)
        if f["sad"] > 0.02:              # a black triangle cuts the outer top corner: droopy eye
            outer, inner = (rect.left - 12, rect.right) if side < 0 else (rect.right + 12, rect.left)
            pygame.draw.polygon(layer, erase, [(outer, rect.top - 12), (inner, rect.top - 12),
                                               (outer, rect.top + f["sad"] * h * 0.55)])
        if f["angry"] > 0.02:            # the same cut on the INNER corner: a frown
            inner, outer = (rect.right + 12, rect.left) if side < 0 else (rect.left - 12, rect.right)
            pygame.draw.polygon(layer, erase, [(inner, rect.top - 12), (outer, rect.top - 12),
                                               (inner, rect.top + f["angry"] * h * 0.5)])

    def _heart(self, layer, rect):
        """A heart = two circles on top + a triangle pointing down."""
        glow = layer.get_flags() & pygame.SRCALPHA
        color = (*PINK, min(255, int(60 * self._glow))) if glow else PINK
        grow = 10 if glow else 0
        r = rect.w / 4 + grow / 2
        top = rect.top + rect.h * 0.15
        for dx in (-rect.w / 4, rect.w / 4):
            pygame.draw.circle(layer, color, (rect.centerx + dx, top + r), r)
        pygame.draw.polygon(layer, color, [(rect.left - grow, top + r * 1.3), (rect.right + grow, top + r * 1.3),
                                           (rect.centerx, rect.bottom + grow)])

    def _draw_mouth(self, layer, center, size, f):
        x, y = center
        half = size * 0.09
        opening = self._mouth * size * 0.10
        if opening > 2:                  # talking: an open, rounded mouth
            # soft sounds -> a wide, flat mouth ("eee"); loud sounds -> narrower and taller ("ooo");
            # and it stretches a little when the sound changes fast (new syllables)
            change = abs(self._mouth - self._last_mouth)
            wide = half * 2 * (1.15 - 0.55 * self._mouth + min(0.3, change * 3))
            rect = pygame.Rect(0, 0, wide, opening + size * 0.012)
            rect.center = (x, y + f["smile"] * size * 0.01)
            if layer.get_flags() & pygame.SRCALPHA:
                pygame.draw.rect(layer, (*config.FACE_COLOR, 45), rect.inflate(14, 14), border_radius=int(rect.h / 2) + 7)
            else:
                pygame.draw.rect(layer, config.FACE_COLOR, rect, border_radius=int(rect.h / 2))
            return
        thick = max(3, int(size * 0.012))
        if f["o"] > 0.3:                 # surprise: a small round "o"
            radius = size * 0.03 * f["o"]
            if layer.get_flags() & pygame.SRCALPHA:
                pygame.draw.circle(layer, (*config.FACE_COLOR, 45), (x, y), radius + 7, thick + 10)
            else:
                pygame.draw.circle(layer, config.FACE_COLOR, (x, y), radius, thick)
            return
        depth = f["smile"] * size * 0.035   # closed: a curved line (smile or frown)
        points = [(x + u * half, y + depth * (1 - u * u) - depth / 2) for u in (i / 10 - 1 for i in range(21))]
        if layer.get_flags() & pygame.SRCALPHA:
            pygame.draw.lines(layer, (*config.FACE_COLOR, 45), False, points, thick + 10)
        else:
            pygame.draw.lines(layer, config.FACE_COLOR, False, points, thick)

    def _subtitles(self, screen, width, height):
        if not hasattr(self, "_font"):
            self._font = pygame.font.Font(None, max(18, height // 18))
        lines = []
        if self.heard:
            lines += [((150, 150, 150), line) for line in wrap(self._font, "You: " + self.heard, width - 40)[-2:]]
        if self.said:
            lines += [((230, 240, 255), line) for line in wrap(self._font, self.said, width - 40)[-3:]]
        if self.listening:
            lines.append((config.FACE_COLOR, "(listening...)"))
        y = height - 12 - len(lines) * self._font.get_linesize()
        for color, line in lines:
            image = self._font.render(line, True, color)
            screen.blit(image, ((width - image.get_width()) / 2, y))
            y += self._font.get_linesize()


if __name__ == "__main__":
    # Demo: every expression for 2.5 seconds, with a fake voice moving the mouth
    start = time.monotonic()
    face = Face(level=lambda: abs(math.sin((time.monotonic() - start) * 9)) * (int(time.monotonic() - start) % 5 < 3))
    if not face.start(on_quit=lambda: setattr(face, "_stop", True)):
        raise SystemExit(f"No face: {face.problem}")
    for name in EXPRESSIONS:
        if face._stop:
            break
        face.show(f"This is my {name} face!", name)
        time.sleep(2.5)
    face.done_talking()
    if not face._stop:
        face.set_sleeping(True)          # and the sleep mode (phase 5)
        time.sleep(6)
    time.sleep(1)
