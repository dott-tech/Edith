"""
face.py - Edith's face (phase 4): two glowing eyes and a mouth, drawn with pygame.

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
does nothing: Edith works exactly as before, just without a face.

The window is also the chat (FACE_CHAT): the conversation in bubbles under the face,
and a text box. Type and press Enter to send; Space or Enter in an empty box = talk
(the microphone); Esc clears the box (or quits when it's empty); F11 = window / full screen (it starts full screen).
Little extras: a status light (camera sees you / listening / thinking / asleep),
sparkle bursts (she recognized you, learned something, good news), floating hearts,
thinking dots, a slow idle sway, a curious squint now and then, and drifting light dust.

Try it on its own:  python face.py   (shows every expression with a fake voice)
"""
import math
import random
import re
import threading
import time
from collections import deque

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
LOVE = re.compile(r"\b(?:love|luv)\s+(?:you|u)\b|\bi\s+love\s+(?:edith|eidith)\b", re.IGNORECASE)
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
        self.loading = False            # the window is open but her brain is still loading
        self.attract = False            # event mode: waiting for the next visitor ("Come say hi!")
        self.space_down = False         # event mode: Space is being held (hold to talk)
        self.can_talk = True            # is there a working microphone?
        self.preview = None             # event mode: camera.preview, the live "what I see" panel
        self.on_presenter = lambda: None   # event mode: Ctrl+Shift+P, "do you recognize me?"
        self.on_relearn = lambda: None     # event mode: Ctrl+Shift+L, learn the presenter in this light
        self.on_flag = lambda: False       # class test: Ctrl+Shift+F, mark her last reply as bad
        self._flagged_until = 0.0
        self.said = ""                  # subtitles
        self.heard = ""
        self.on_quit = lambda: None     # main.py: window closed / Esc
        self.on_talk = lambda: None     # main.py: space bar = push to talk
        self.on_text = lambda text: None    # main.py: a message typed in the window
        self.history = deque(maxlen=14)     # the chat: ("her" / "you", text, when it arrived)
        self.typing = ""                    # what's in the text box right now
        self._swallow_space = False         # the space that started push-to-talk isn't typed
        self._particles = []                # sparkles and hearts (celebrate)
        self._dust = [(random.random(), random.random(), random.uniform(0.2, 1.0)) for _ in range(28)]
        self._squint_until = 0.0
        self._next_squint = time.monotonic() + random.uniform(12, 25)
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

    def start(self, on_quit=None, on_talk=None, on_text=None):
        """Open the window in its own thread. Returns True if the face is showing."""
        if not config.FACE_ENABLED:
            self.problem = "FACE_ENABLED is False in config.py"
            return False
        if pygame is None:
            self.problem = "pygame is not installed (pip install pygame-ce)"
            return False
        self.on_quit = on_quit or self.on_quit
        self.on_talk = on_talk or self.on_talk
        self.on_text = on_text or self.on_text
        threading.Thread(target=self._run, daemon=True).start()
        self._started.wait(timeout=5)
        return self.ready

    def show(self, text, expression="neutral"):
        """She's about to say `text` with this expression."""
        self.said, self.thinking = text, False
        self.expression = expression
        self.until = math.inf           # hold it while she talks...
        if text:
            self.history.append(("her", text, time.monotonic()))
        if expression == "excited":
            self.celebrate("sparks")
        elif expression == "love":
            self.celebrate("hearts")

    def done_talking(self):
        self.until = time.monotonic() + config.FACE_HOLD_SECONDS    # ...then a little longer

    def you_said(self, text):
        self.heard = text
        if text:
            self.history.append(("you", text, time.monotonic()))

    def clear_chat(self):
        """A new person: the chat panel starts empty (privacy: nobody reads someone else's chat)."""
        self.history.clear()
        self.typing = ""

    def celebrate(self, kind="sparks"):
        """A burst of sparkles (or floating hearts) from her face: she recognized you,
        learned something, or heard good news."""
        for _ in range(26 if kind == "sparks" else 9):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(0.004, 0.012) if kind == "sparks" else random.uniform(0.002, 0.004)
            self._particles.append({"kind": kind, "x": 0.5, "y": 0.42, "life": 1.0,
                                    "vx": math.cos(angle) * speed, "vy": math.sin(angle) * speed * 0.8
                                    - (0.006 if kind == "hearts" else 0)})

    def set_attract(self, on):
        """Event mode: between visitors. Eyes stay open, the screen invites the next person."""
        self.attract = on
        if on:
            self.said, self.heard, self.listening, self.thinking = "", "", False, False
            self.clear_chat()

    def set_listening(self, on):
        self.listening = on

    def set_thinking(self, on=True):
        self.thinking = on

    def set_sleeping(self, on):
        """Sleep mode: eyes close, she breathes slowly, little z's float up. Waking up = eyes open."""
        self.sleeping = on
        if on:
            self.said, self.heard, self.listening, self.thinking = "", "", False, False
            self.clear_chat()                # the next person never sees this conversation
            self._fell_asleep = time.monotonic()

    def close(self):
        self._stop = True

    # ---------- The window (runs in its own thread) ----------

    def _run(self):
        try:
            pygame.init()
            pygame.display.set_caption(config.ROBOT_NAME)
            self._screen = self._make_screen(config.FACE_FULLSCREEN)
            clock = pygame.time.Clock()
            self.ready = True
        except Exception as error:      # no screen (e.g. over SSH), driver problem...
            self.problem = str(error)
            self._started.set()
            return
        self._started.set()
        try:
            pygame.key.start_text_input()
            pygame.key.set_repeat(400, 35)      # hold Backspace to delete more
            bad_frames = 0
            while not self._stop:
                for event in pygame.event.get():
                    self._handle(event)
                try:
                    self.draw(self._screen, time.monotonic())
                    bad_frames = 0
                except Exception as error:      # one bad frame: skip it, don't lose the whole face
                    bad_frames += 1
                    if bad_frames == 1:
                        print(f"\n[face] skipped a frame: {error}")
                    if bad_frames >= 60:        # broken for 2 seconds straight: give up (below)
                        raise
                pygame.display.flip()
                clock.tick(config.FACE_FPS)
        except Exception as error:      # never let the face crash the demo
            print(f"\n[face off] {error}")
        finally:
            self.ready = False
            pygame.quit()

    def _make_screen(self, full):
        """Full screen = the screen's own size (1920x1080 on this laptop), so nothing is
        stretched; else a normal window. Everything is drawn from the size, so both work."""
        self.full = full
        if full:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)   # (0, 0) = the screen's size
        else:
            screen = pygame.display.set_mode(config.FACE_SIZE)
        pygame.mouse.set_visible(not full)
        for name in ("_chat_font", "_hint_font", "_z_font", "_font", "_small", "_invite_font", "_invite_small", "_vision_font", "_notice_font"):
            self.__dict__.pop(name, None)          # new size: make the letters again at the right size
        return screen

    def _handle(self, event):
        """Keys and typing in the window. The chat box works like any text box."""
        event_mode = config.EVENT_MODE
        if event.type == pygame.QUIT:
            if not event_mode:                      # (at the event: Alt+F4 does nothing)
                self.on_quit()
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_SPACE:
                self.space_down = False
        elif event_mode and event.type == getattr(pygame, "WINDOWFOCUSLOST", -1):
            self.space_down = False                 # the key-up will never arrive
        elif event.type == pygame.KEYDOWN:
            if event_mode and event.key == pygame.K_q and event.mod & pygame.KMOD_CTRL and event.mod & pygame.KMOD_SHIFT:
                self.on_quit()                      # the presenter's secret exit: Ctrl+Shift+Q
            elif event_mode and event.key == pygame.K_p and event.mod & pygame.KMOD_CTRL and event.mod & pygame.KMOD_SHIFT:
                self.on_presenter()                 # the presenter steps up: she checks the face
            elif event_mode and event.key == pygame.K_l and event.mod & pygame.KMOD_CTRL and event.mod & pygame.KMOD_SHIFT:
                self.on_relearn()                   # setup: fresh photos of the presenter
            elif config.CLASS_TEST and event.key == pygame.K_f and event.mod & pygame.KMOD_CTRL and event.mod & pygame.KMOD_SHIFT:
                if self.on_flag():                  # class test: this reply goes on the "to fix" list
                    self._flagged_until = time.monotonic() + 1.5
            elif event_mode and event.key == pygame.K_SPACE and not self.typing:
                if not self.space_down:             # (holding the key repeats it: one press only)
                    self.space_down = True
                    self.on_talk()
            elif event_mode and event.key == pygame.K_F11:
                pass
            elif event_mode and event.key == pygame.K_ESCAPE:
                self.typing = ""
            elif event_mode and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not self.typing.strip():
                pass                                # an empty Enter does nothing
            elif event.key == pygame.K_F11:
                self._screen = self._make_screen(not self.full)
            elif event.key == pygame.K_ESCAPE:
                if self.typing:
                    self.typing = ""                # Esc clears the box...
                else:
                    self.on_quit()                  # ...or quits when it's empty
            elif self.sleeping and event.key not in (pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_LCTRL, pygame.K_RCTRL):
                self.on_talk()                      # asleep: any key wakes her (the letter is still typed)
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    self._swallow_space = event.key == pygame.K_SPACE
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.typing.strip():
                    self.on_text(self.typing.strip())   # send
                    self.typing = ""
                else:
                    self.on_talk()                  # empty box + Enter = talk
            elif event.key == pygame.K_BACKSPACE:
                self.typing = self.typing[:-1]
            elif event.key == pygame.K_SPACE and not self.typing:
                self.on_talk()                      # empty box + Space = talk
                self._swallow_space = True
            elif event.key == pygame.K_v and event.mod & pygame.KMOD_CTRL:
                try:
                    pasted = pygame.scrap.get_text() if hasattr(pygame.scrap, "get_text") else ""
                except Exception:
                    pasted = ""
                self.typing = (self.typing + (pasted or "").replace("\n", " "))[:300]
        elif event.type == pygame.TEXTINPUT:
            if self.space_down and event.text == " ":
                return                              # holding Space to talk types nothing
            if self._swallow_space and event.text == " ":
                self._swallow_space = False
                return
            self._swallow_space = False
            if len(self.typing) < 300:
                self.typing += event.text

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
        full_height = height
        if config.FACE_CHAT:
            height = int(height * (1 - config.FACE_CHAT_PANEL))   # the face lives above the chat panel
        self._draw_dust(screen, width, height, now)
        size = min(width, height * 1.6)
        breath = math.sin(now * 2 * math.pi / (7 if self.sleeping else 4))   # a slow "breath" (slower asleep)
        self._glow = 1.0 + 0.35 * breath                           # the glow gets brighter and dimmer
        eye_w = size * 0.17 * f["width"]
        blink = 1.0 if self.sleeping else self._blink(now)            # no blinking with closed eyes
        eye_h = size * 0.24 * f["height"] * blink * (1 + 0.015 * breath)
        sway_x = math.sin(now * 0.45) * size * 0.008 if not self.sleeping else 0   # a slow, living sway
        sway_y = math.sin(now * 0.7) * size * 0.004
        eye_y = height * 0.44 + sway_y - loud * size * 0.012       # eyes bounce a little as she talks
        eye_y -= f["bounce"] * abs(math.sin(now * 7)) * size * 0.025   # excited: hop hop hop
        shift_x, shift_y = f["look_x"] * size * 0.04 + sway_x, f["look_y"] * size * 0.03
        if self.expression == "neutral" and not (self.sleeping or self.listening or self.thinking) and now > self._next_squint:
            self._squint_until, self._next_squint = now + 0.9, now + random.uniform(12, 25)   # a curious squint
        # Two passes: first the soft glow (see-through, on its own layer), then the solid shapes on top
        glow = pygame.Surface((width, height), pygame.SRCALPHA)
        for layer in (glow, screen):
            for side in (-1, 1):                                   # left eye, then right eye
                center = (width / 2 + side * size * 0.2 + shift_x, eye_y + shift_y)
                h = eye_h * (1 - 0.93 * f["wink"]) if side > 0 else eye_h   # wink: the right eye closes
                if side > 0 and now < self._squint_until:
                    h *= 0.72                                       # curious: one eye narrows
                self._eye(layer, center, eye_w, max(h, 3), side, f)
            self._draw_mouth(layer, (width / 2 + shift_x * 0.5, height * 0.72 + sway_y), size, f)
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
        if self.thinking and not self.sleeping:
            self._thinking_dots(screen, width / 2 + size * 0.31, eye_y - size * 0.2, size, now)
        self._draw_particles(screen, width, height, size)
        self._status(screen, now)
        if self.preview:
            self._vision_panel(screen, width, full_height, now)
        if config.CLASS_TEST:
            self._test_notice(screen, width, full_height, now)
        if config.FACE_CHAT:
            self._chat_panel(screen, width, height, full_height, now)
            if self.attract and not self.history and not self.typing and not self.listening:
                self._invite(screen, width, height, full_height, now)
        elif config.FACE_SUBTITLES:
            self._subtitles(screen, width, height)

    # ---------- The extras ----------

    def _draw_dust(self, screen, width, height, now):
        """Faint specks of light drifting up behind her: the screen never looks dead."""
        dust = pygame.Surface((width, height), pygame.SRCALPHA)
        for i, (x, y, speed) in enumerate(self._dust):
            yy = (y - now * 0.012 * speed) % 1.0
            xx = (x + math.sin(now * 0.3 + i) * 0.01) % 1.0
            alpha = int(40 + 50 * speed * (0.5 + 0.5 * math.sin(now * 1.3 + i)))
            pygame.draw.circle(dust, (*config.FACE_COLOR, alpha), (xx * width, yy * height), 1 + speed * 1.5)
        screen.blit(dust, (0, 0))

    def _thinking_dots(self, screen, x, y, size, now):
        """Three dots bouncing one after another: she's working on it."""
        for i in range(3):
            hop = max(0.0, math.sin(now * 6 - i * 0.7)) * size * 0.02
            pygame.draw.circle(screen, config.FACE_COLOR, (x + i * size * 0.035, y - hop), max(3, size * 0.011))

    def _draw_particles(self, screen, width, height, size):
        if not self._particles:
            return
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        alive = []
        for p in self._particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 0.0003 if p["kind"] == "sparks" else -0.00005
            p["life"] -= 0.025 if p["kind"] == "sparks" else 0.012
            if p["life"] <= 0:
                continue
            alive.append(p)
            alpha = int(255 * p["life"])
            px, py = p["x"] * width, p["y"] * height
            if p["kind"] == "sparks":
                r = size * 0.008 * (0.5 + p["life"])
                color = (255, 255, 255, alpha) if random.random() < 0.3 else (*config.FACE_COLOR, alpha)
                pygame.draw.line(layer, color, (px - r, py), (px + r, py), 2)
                pygame.draw.line(layer, color, (px, py - r), (px, py + r), 2)
            else:
                r = size * 0.012
                pygame.draw.circle(layer, (*PINK, alpha), (px - r / 2, py), r / 1.6)
                pygame.draw.circle(layer, (*PINK, alpha), (px + r / 2, py), r / 1.6)
                pygame.draw.polygon(layer, (*PINK, alpha), [(px - r * 1.1, py + r * 0.15), (px + r * 1.1, py + r * 0.15),
                                                             (px, py + r * 1.3)])
        self._particles = alive
        screen.blit(layer, (0, 0))

    def _status(self, screen, now):
        """A small light in the corner: what she's doing right now."""
        if not hasattr(self, "_small"):
            self._small = pygame.font.Font(None, max(20, screen.get_height() // 40))
        if self.loading:
            color, label = (255, 200, 60), "starting up"
        elif self.sleeping:
            color, label = (90, 90, 140), "asleep"
        elif self.listening:
            color, label = (255, 70, 90), "listening"
        elif self.thinking:
            color, label = (255, 200, 60), "thinking"
        elif self.look() is not None:
            color, label = (60, 220, 120), "I see you"
        else:
            color, label = (80, 80, 80), "online"
        pulse = 0.6 + 0.4 * abs(math.sin(now * 3)) if label in ("listening", "thinking", "starting up") else 1.0
        dot = tuple(int(c * pulse) for c in color)
        text = self._small.render(label, True, (150, 150, 160))
        r = max(5, text.get_height() // 4)
        pygame.draw.circle(screen, dot, (12 + r, 10 + text.get_height() // 2), r)
        screen.blit(text, (18 + 2 * r, 10))

    def _chat_panel(self, screen, width, top, height, now):
        """The chat, "floating glass" style: no panel, just see-through bubbles floating over the
        bottom of the screen (hers lined in her color, yours in white), newest at the bottom, older
        ones fading out. Under them, a rounded text box with a little microphone."""
        if not hasattr(self, "_chat_font"):
            self._chat_font = pygame.font.Font(None, max(20, height // 28))
            self._hint_font = pygame.font.Font(None, max(16, height // 44))
        font, line_h = self._chat_font, self._chat_font.get_linesize()
        cyan = config.FACE_COLOR
        column = min(width - 32, 1100)                 # a column in the middle: easy to read
        left = (width - column) // 2

        # A soft dark fade behind the chat, so the floating dust never fights the words
        fade = pygame.Surface((width, height - top + line_h * 3), pygame.SRCALPHA)
        rows = fade.get_height()
        for y in range(0, rows, 4):
            pygame.draw.rect(fade, (0, 0, 0, int(150 * y / rows)), (0, y, width, 4))
        screen.blit(fade, (0, height - rows))

        # The text box: a glass pill
        box_h = line_h + 18
        box = pygame.Rect(left, height - box_h - 18, column, box_h)
        active = bool(self.typing) or self.listening
        self._glass(screen, box, (255, 255, 255, 16), (*cyan, 200 if active else 90), box_h // 2)
        mic = (box.right - box_h // 2 - 4, box.centery)
        self._mic(screen, mic, box_h * 0.32, now)
        text_x, text_w = box.x + box_h // 2, box.w - box_h * 2
        if self.typing:
            shown = self.typing
            while font.size(shown)[0] > text_w and len(shown) > 1:
                shown = shown[1:]                   # long text: show the end, where you're typing
            screen.blit(font.render(shown, True, (235, 242, 250)), (text_x, box.centery - line_h // 2 + 2))
            if int(now * 2) % 2 == 0:               # the blinking cursor
                cx = text_x + font.size(shown)[0] + 2
                pygame.draw.line(screen, cyan, (cx, box.centery - line_h // 2 + 2), (cx, box.centery + line_h // 2 - 2), 2)
        else:
            if self.loading:
                hint, color = "Waking up... one moment", (110, 128, 144)
            elif self.sleeping:
                hint, color = "She's asleep. Press any key to wake her", (110, 120, 160)
            elif self.listening:
                hint = "Listening... let go of Space when you're done" if config.EVENT_MODE \
                    else "Listening... talk now, then press Enter"
                color = (255, 120, 135)
            else:
                hint, color = f"Message {config.ROBOT_NAME}", (110, 128, 144)
            screen.blit(font.render(hint, True, color), (text_x, box.centery - line_h // 2 + 2))
            keys_text = "Enter send    Space talk    Esc quit    F11 window"
            if config.EVENT_MODE:
                keys_text = "Hold Space to talk    Enter to send" if self.can_talk else "Type and press Enter"
            keys = self._hint_font.render(keys_text, True, (70, 88, 102))
            if text_x + font.size(hint)[0] + 40 < mic[0] - box_h // 2 - keys.get_width():
                screen.blit(keys, (mic[0] - box_h // 2 - 8 - keys.get_width(), box.centery - keys.get_height() // 2))

        # The bubbles, newest at the bottom; each one slides up and fades in when it arrives
        y = box.y - 14
        max_w = int(column * 0.7)
        # list(): a snapshot (main.py adds messages from another thread while we draw)
        for age, (who, text, born) in enumerate(reversed(list(self.history))):
            lines = wrap(font, text, max_w - 32)[-4:]
            bubble_h = len(lines) * line_h + 16
            if y - bubble_h < top:
                break
            # 0 -> 1 in a quarter of a second. Kept >= 0: a message added by the other thread
            # a moment AFTER this frame read the clock is "from the future" (a negative fade
            # made a negative color, and pygame refused it: that crashed the window once)
            fresh = min(1.0, max(0.0, (now - born) / 0.25))
            fade_old = max(0.35, 1.0 - age * 0.16)             # older messages are dimmer
            alpha = fresh * fade_old
            bubble_w = max(font.size(line)[0] for line in lines) + 32
            x = left if who == "her" else left + column - bubble_w
            rect = pygame.Rect(x, y - bubble_h + (1 - fresh) * 12, bubble_w, bubble_h)
            if who == "her":
                fill, edge, ink = (*cyan, int(46 * alpha)), (*cyan, int(175 * alpha)), (225, 246, 255)
            else:
                fill, edge, ink = (255, 255, 255, int(28 * alpha)), (255, 255, 255, int(60 * alpha)), (205, 212, 222)
            self._glass(screen, rect, fill, edge, min(line_h, bubble_h // 2))
            for i, line in enumerate(lines):
                image = font.render(line, True, ink)
                image.set_alpha(int(255 * alpha))
                screen.blit(image, (x + 16, rect.y + 8 + i * line_h))
            y = rect.y - 10

    def _vision_panel(self, screen, width, height, now):
        """Event mode: what the camera sees, live, with her face boxes."""
        panel_w = int(min(width * 0.21, 420))
        seen = self.preview(panel_w)
        if not seen:
            return
        if not hasattr(self, "_vision_font"):
            self._vision_font = pygame.font.Font(None, max(18, height // 40))
        font, cyan = self._vision_font, config.FACE_COLOR
        w, h = seen["size"]
        x, y = width - w - 16, 16 + font.get_linesize() + 4
        title = font.render("WHAT I SEE  (live)", True, (150, 175, 190))
        screen.blit(title, (x, 14))
        picture = pygame.image.frombuffer(seen["pixels"], (w, h), "RGB")
        screen.blit(picture, (x, y))
        pygame.draw.rect(screen, (*cyan,), (x - 1, y - 1, w + 2, h + 2), 1, border_radius=4)
        for index, (bx, by, bw, bh) in enumerate(seen["boxes"]):
            left, top, right, bottom = x + bx, y + by, x + bx + bw, y + by + bh
            arm = max(6, bw * 0.25)
            for cx, cy, dx, dy in ((left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1)):
                pygame.draw.line(screen, cyan, (cx, cy), (cx + dx * arm, cy), 2)
                pygame.draw.line(screen, cyan, (cx, cy), (cx, cy + dy * arm), 2)
            if index == 0 and not seen["enrolling"]:
                name = f"{seen['live'][0]}  {seen['live'][1]}% match" if seen["live"] else "Face found"
                image = font.render(name, True, (5, 15, 22))
                tag = pygame.Rect(0, 0, image.get_width() + 10, image.get_height() + 4)
                tag.bottomleft = (max(x, min(left, x + w - tag.w)), max(y + tag.h, top - 2))
                pygame.draw.rect(screen, (120, 255, 170) if seen["live"] else cyan, tag, border_radius=3)
                screen.blit(image, (tag.x + 5, tag.y + 2))
        if seen["enrolling"]:                       # she's learning this face: a scan line + progress
            done, total = seen["enrolling"]
            scan = y + (0.5 + 0.5 * math.sin(now * 5)) * h
            pygame.draw.line(screen, (120, 255, 170), (x, scan), (x + w, scan), 2)
            pygame.draw.rect(screen, (20, 35, 45), (x, y + h + 5, w, 6), border_radius=3)
            pygame.draw.rect(screen, (120, 255, 170), (x, y + h + 5, int(w * done / max(total, 1)), 6), border_radius=3)
            label = font.render(f"Learning your face... {done}/{total}", True, (120, 255, 170))
            screen.blit(label, (x, y + h + 15))

    def _test_notice(self, screen, width, height, now):
        """Class test: everyone can see that this version keeps the chat."""
        if not hasattr(self, "_notice_font"):
            self._notice_font = pygame.font.Font(None, max(20, height // 42))
        flagged = now < self._flagged_until
        words = "Marked for fixing" if flagged else "TEST VERSION: chats are saved to fix my mistakes. Say \"forget me\" to delete yours."
        text = self._notice_font.render(words, True, (20, 16, 6))
        tag = pygame.Rect(0, 0, text.get_width() + 24, text.get_height() + 10)
        tag.midtop = (width // 2, 8)
        pygame.draw.rect(screen, (120, 255, 170) if flagged else (255, 200, 70), tag, border_radius=8)
        screen.blit(text, (tag.x + 12, tag.y + 5))

    def _invite(self, screen, width, top, height, now):
        """Event mode, between visitors: a big, gently pulsing invitation."""
        if not hasattr(self, "_invite_font"):
            self._invite_font = pygame.font.Font(None, max(36, height // 9))
            self._invite_small = pygame.font.Font(None, max(22, height // 26))
        pulse = 0.72 + 0.28 * abs(math.sin(now * 1.4))
        big = self._invite_font.render("Come say hi!", True, config.FACE_COLOR)
        big.set_alpha(int(255 * pulse))
        how = "Hold SPACE and talk to me, or just type" if self.can_talk else "Type something and press Enter"
        small = self._invite_small.render(how, True, (205, 215, 225))
        y = top + (height - top) // 8
        screen.blit(big, ((width - big.get_width()) // 2, y))
        screen.blit(small, ((width - small.get_width()) // 2, y + big.get_height() + 8))

    def _glass(self, screen, rect, fill, edge, radius):
        """A see-through rounded box with a thin bright edge (glass)."""
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        local = layer.get_rect()
        pygame.draw.rect(layer, fill, local, border_radius=int(radius))
        pygame.draw.rect(layer, edge, local, 1, border_radius=int(radius))
        screen.blit(layer, rect.topleft)

    def _mic(self, screen, center, size, now):
        """A little microphone in the text box. Red and pulsing while she listens."""
        if self.listening:
            color = tuple(int(c * (0.6 + 0.4 * abs(math.sin(now * 3)))) for c in (255, 80, 100))
            pygame.draw.circle(screen, (*color,), center, int(size * 1.6), 1)
        else:
            color = config.FACE_COLOR
        x, y = center
        w = max(4, int(size * 0.75))
        head = pygame.Rect(0, 0, w, int(size * 1.3))
        head.midbottom = (x, y + size * 0.25)
        pygame.draw.rect(screen, color, head, border_radius=w // 2)
        arc = pygame.Rect(0, 0, int(size * 1.3), int(size * 1.2))
        arc.center = (x, y)
        pygame.draw.arc(screen, color, arc, math.pi, 2 * math.pi, 2)
        pygame.draw.line(screen, color, (x, y + size * 0.6), (x, y + size * 0.9), 2)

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
            x = width * 0.70 + math.sin(t * 5) * 12 + t * width * 0.06
            y = height * 0.40 - t * height * 0.3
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
