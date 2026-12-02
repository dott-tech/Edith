"""
main.py - starts Edith and runs the conversation loop.

One run of the program can talk to many people, one after another.
A conversation ends when:
- the person says goodbye,
- they say someone else wants to talk ("switch person", "meet my friend"),
- they say nothing for IDLE_TIMEOUT_SECONDS (they probably walked away).
Then Edith asks who's next. Typing 'quit' closes the program.

Phase 2: Edith answers in text AND out loud.
Phase 3: you can TALK to her: press Enter on an empty line, speak, and she
stops listening when you're quiet (ears.py). Typing still works at any
moment, so if the microphone ever fails during the demo, just type.
(Typing 'quit' closes the program; saying "quit" doesn't, so a sentence
like "don't quit" can never shut her down.)
Phase 4: she has a FACE (face.py): a window with glowing eyes and a mouth
that moves with her voice. Space bar in that window = push to talk,
Esc or closing it = quit, F11 = full screen.
Phase 5: SLEEP MODE + sound effects (sounds.py). After a goodbye, a long
silence or "go to sleep", her eyes close and little z's float up. Any key,
Enter, typing (or "hey eidith" in auto-listen mode) wakes her. Small chimes
play when she starts/stops listening, learns something, falls asleep and wakes.
Phase 6: she SEES (camera.py). Her eyes follow your face, a face walking up
wakes her, and she recognizes people who let her remember their face
("Wait, I know that face!"), so they don't have to say their name.
"""
import os
import queue
import re
import sys
import threading
import time

import config
from brain import Brain, looks_like_question
from conversation_rules import CAN_BE_NAME
from camera import Camera
from class_log import ClassLog
from ears import Ears
from face import Face, expression_for
from memory import Memory
from sounds import Sounds
from voice import Voice

# Typed lines arrive here from a background thread (see _read_keyboard).
_inbox = queue.Queue()
voice = None   # created in run()
ears = None    # created in run()
sounds = Sounds.__new__(Sounds)    # created in run(); until then a silent one
sounds.ready = False
face = Face()  # started in run(); does nothing if there's no screen
camera = Camera()   # started in run(); does nothing without a camera
notebook = ClassLog()   # class test only: keeps the chats, to fix her afterwards
feeling = lambda text: "neutral"   # brain.composer.feeling, for the face's expression
brain_lines = None   # brain.say_line, for "I didn't catch that"
_ear_errors = 0
_spoken = False      # was the last thing the person said spoken (not typed)?
_recognized = False  # did she recognize this person's face? (phase 6)
_handoff = None      # what a NEW person said when they woke her from someone else's nap


SHUTDOWN = "\0shutdown"   # event mode: only the presenter's secret key sends this
PRESENTER = "\0presenter"  # event mode: Ctrl+Shift+P, "she checks if it's the presenter"
RELEARN = "\0relearn"      # event mode: Ctrl+Shift+L, learn the presenter in this room's light
_event_face = None         # event mode: the name of a face she just recognized


def typed_in_window(text):
    """A message typed in her window's chat box: the same as typing in the terminal."""
    text = text.replace("\0", "")
    print(text)
    _inbox.put(text)


def _read_keyboard():
    """
    Runs in a background thread and puts every typed line into the inbox.
    Why? Python's input() waits forever, but Edith needs to notice when
    nobody has said anything for a while. With the inbox, the main loop
    can wait with a time limit. This works the same on Windows and on the Pi.
    """
    if sys.stdin is None or config.EVENT_MODE:   # shortcut or event: no terminal, the window is the chat
        return
    for line in sys.stdin:
        _inbox.put(line.strip())
    _inbox.put(None)   # keyboard input was closed


def say(text, reply=None):
    """Show the text (plus debug info), then say it out loud."""
    print(f"{config.ROBOT_NAME}: {text}")
    if reply is not None and config.DEBUG:
        show_debug(reply)
    if reply is not None:
        face.show(text, expression_for(reply.intent, reply.source, feeling(text), text, face.heard))
    else:
        face.show(text, expression_for(feeling=feeling(text), text=text))
    try:
        voice.speak(text)   # waits until she's finished talking
    except Exception as error:               # speaker unplugged: the reply is still on the screen
        print(f"[voice] {error}")
    face.done_talking()


def listen(timeout=None):
    """
    Wait for the person to say something: typed, or spoken.
    - typed line: used as it is
    - empty line (just Enter): she listens to the microphone (push to talk)
    - LISTEN_MODE = "auto": she listens all the time, typing still works
    Returns the text, or None if `timeout` seconds pass in silence.
    """
    print("You: ", end="", flush=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    auto = config.LISTEN_MODE == "auto"
    while True:
        if auto and ears.ready and _inbox.empty():
            heard = hear(give_up_after=1.0, announce=False)   # short tries, so typing still gets in
            if heard:
                return heard
            if deadline is not None and time.monotonic() > deadline:
                print()
                return None
            continue
        try:
            # Short waits in a loop so Ctrl+C always works, on every OS
            text = _inbox.get(timeout=0.2)
        except queue.Empty:
            if config.EVENT_MODE and deadline is not None and (face.typing or face.space_down):
                deadline = time.monotonic() + timeout     # still typing or talking: not gone
            if deadline is not None and time.monotonic() > deadline:
                print()
                return None
            continue
        if text is None:
            raise EOFError   # input closed: shut down
        if text in (PRESENTER, RELEARN):
            continue                              # (only mean something on the "Come say hi!" screen)
        global _spoken
        _spoken = False
        if text == "" and ears.ready:
            heard = hear()
            if heard:
                return heard
            if deadline is not None:
                deadline = time.monotonic() + timeout     # she was listening, not idle
            print("You: ", end="", flush=True)
            continue
        return text


def hear_while_held():
    """Event mode: she records only while Space is held, so the crowd isn't picked up."""
    global _ear_errors, _spoken
    if not face.space_down:                       # pressed while she was talking, and already let go
        return None
    try:
        face.set_listening(True)
        text, seconds = ears.listen_held(lambda: face.space_down)
        _ear_errors = 0
    except Exception as error:                    # mic unplugged in the middle of the event
        _ear_errors += 1
        print(f"\n[ears] microphone problem: {error}")
        if _ear_errors >= 2:
            ears.ready = False
            face.can_talk = False                 # the screen now says "type"
        return None
    finally:
        face.set_listening(False)
    if text:
        sounds.play("listen_off")
        print(f"You (said): {text}")
        _spoken = True
        return text
    say(brain_lines("hold_hint" if seconds < 0.8 else "didnt_hear"))
    return None


def hear(give_up_after=None, announce=True):
    """Push to talk: record until you're quiet (or press Enter), then speech -> text."""
    global _ear_errors, _spoken
    if config.EVENT_MODE and face.ready:
        return hear_while_held()
    if announce:
        print("(listening... talk now. Press Enter when you're done)", flush=True)
    try:
        if announce:
            sounds.play("listen_on", wait=True)     # a chime BEFORE recording, so the mic doesn't hear it
        face.set_listening(True)
        text, seconds = ears.listen(should_stop=lambda: not _inbox.empty(), give_up_after=give_up_after)
        _ear_errors = 0
    except Exception as error:                    # mic unplugged mid-demo, driver hiccup...
        face.set_listening(False)
        _ear_errors += 1
        print(f"\n[ears] microphone problem: {error}. You can type instead.")
        if _ear_errors >= 2:
            ears.ready = False                    # stop trying: typing only from now on
            print("[ears off] typing only from now on.")
        return None
    face.set_listening(False)
    if _inbox.queue and _inbox.queue[0] == "":
        _inbox.get()                              # the Enter that stopped the recording
    if text:
        if announce:
            sounds.play("listen_off")
        print(f"You (said): {text}")
        _spoken = True
        return text
    if announce:
        if seconds:
            say(brain_lines("didnt_hear"))        # there was sound, but no words she could understand
        elif ears.last_peak < 1e-4:
            print("(didn't hear anything: the microphone sends complete silence. Is it muted? Windows: "
                  "Settings > Privacy & security > Microphone > 'Let desktop apps access your microphone')")
        else:
            print("(didn't hear anything)")
    return None


def wants_to_quit(text):
    if config.EVENT_MODE:                    # a visitor typing "quit" is just a message
        return text == SHUTDOWN
    return text.lower() in config.QUIT_WORDS


def wait_for_visitor():
    """Event mode, between visitors: "Come say hi!" until someone holds Space or types.
    Also watches the camera: a face that ARRIVES and that she knows gets greeted by name.
    Returns what they said (so "hi im sara" needs no second question), "" for a face she
    recognized, or None to shut down."""
    face.set_attract(True)
    there = camera.sees_face()               # whoever just left the chat must step away first
    while True:
        found = None
        if not camera.sees_face():
            there = False
        elif not there and camera.sees_face(0.8):
            there = True
            found = event_face_check()
        if found is None:
            try:
                text = _inbox.get(timeout=0.2)
            except queue.Empty:
                continue
            if text == RELEARN:
                say(brain_lines("event_relearn_start"))
                say(brain_lines("event_relearn_done" if camera.relearn_presenter() else "event_relearn_failed"))
                face.set_attract(True)
                there = camera.sees_face()    # (you're still standing there: no greeting yet)
                continue
            if text == PRESENTER:
                found = presenter_check()
                if found is None:
                    continue
        else:
            text = found
        if text is None:
            raise EOFError
        if wants_to_quit(text):
            face.set_attract(False)
            return None
        if found is not None:
            face.set_attract(False)
            return found
        if text == "":
            text = hear_while_held() if ears.ready else None
            if not text:
                continue
        face.set_attract(False)
        return text


def clear_yes(answer):
    """Consent for a face has to be a real yes: "yes", "sure", "ok do it", not "ok but no"."""
    return bool(YES.search(answer)) and len(answer.split()) <= 6 and \
        not re.search(r"\b(?:no|not|don'?t|dont|never|but|wait|later)\b", answer, re.IGNORECASE)


def event_face_check():
    """A face just arrived on the "Come say hi!" screen. Someone she knows? Returns "" (yes,
    _event_face has the name), what they answered instead, or None (a stranger)."""
    global _event_face, _recognized
    camera.expire_guests()
    name, distance = camera.recognize(1.0)
    if not name:
        return None
    key = name.lower()
    known = key == config.EVENT_PRESENTER or camera.is_guest(key) or camera.is_known(key)
    notebook.face(("sure" if distance <= config.EVENT_FACE_SURE else "unsure" if distance <= config.EVENT_FACE_ASK else "too far")
                  + (" (closest: a known face)" if known else ""), distance)
    if key == config.EVENT_PRESENTER:
        if distance > config.EVENT_FACE_SURE:     # never call a stranger her creator
            return None
        _event_face, _recognized = camera.display_name(key), "presenter"
        return ""
    if not (camera.is_guest(key) or camera.is_known(key)) or distance > config.EVENT_FACE_ASK:
        return None                               # (same limits for a saved face as for a guest)
    guest = camera.display_name(key)
    if distance <= config.EVENT_FACE_SURE:
        _event_face, _recognized = guest, "sure"
        return ""
    face.set_attract(False)                       # not sure: a question costs nothing
    say(brain_lines("face_maybe", name=guest))
    answer = listen(timeout=15)
    if answer and clear_yes(answer):
        _event_face, _recognized = guest, "confirmed"
        return ""
    if answer:
        face.you_said(answer) if not wants_to_quit(answer) else None
        return answer
    face.set_attract(True)
    return None


def event_who_is_talking(brain):
    """Someone TALKS to her at the event. She also greets faces that arrive, but after a chat ends
    the same person may stay there and just talk again: she asked their name and called them
    "Friend" (a real test). So she looks again, every time. Never the LAST visitor's name: it can
    be somebody else now, and the limits are the same as for a face that arrives.
    Returns (name or None, what they said instead of yes or no, or None)."""
    global _event_face
    if not (camera.ready and camera.sees_face()):
        return None, None
    answer = event_face_check()
    face.set_attract(False)                       # (the check can put the "Come say hi!" screen back)
    known, _event_face = _event_face, None
    if known or not answer:
        return known, None
    if wants_to_quit(answer):
        return None, answer
    rest = NO.sub("", answer).strip(" ,.!?")      # "no im Ali" -> "im Ali"
    name = brain.extract_name(rest) if rest else None
    return (guest_name(name) if name else None), (None if name or not rest else rest)


def presenter_check():
    """Ctrl+Shift+P: the presenter is in front of her and the crowd is watching. A real check
    with the camera (a bit more forgiving, since you asked), never a fake one."""
    global _event_face, _recognized
    name, distance = camera.recognize(1.5)
    limit = config.EVENT_FACE_ASK if camera.presenter_fresh else config.FACE_MATCH_DISTANCE    # (old photos drift)
    if name and name.lower() == config.EVENT_PRESENTER and distance <= limit:
        _event_face, _recognized = camera.display_name(name.lower()), "presenter"
        return ""
    say(brain_lines("event_presenter_miss"))
    face.set_attract(True)
    return None


HEAVY_MOMENTS = ("grief", "crisis", "mood_bad", "conflict", "hurt_event", "life_heavy", "life_talk")


def offer_guest_face(brain, name):
    """"Can I remember your face for 10 minutes?" Only a clear yes saves anything.
    Returns True (saved: time to walk away), or what they said instead, or None."""
    say(brain.say_line("event_face_offer", minutes=config.EVENT_GUEST_MINUTES))
    answer = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
    if answer is None or wants_to_quit(answer):
        return answer
    face.you_said(answer)
    if about_the_offer(answer):
        say(brain.say_line("event_face_explain", minutes=config.EVENT_GUEST_MINUTES))
        answer = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
        if answer is None or wants_to_quit(answer):
            return answer
        face.you_said(answer)
    if clear_yes(answer):
        say(brain.say_line("event_face_hold"))
        if camera.enroll_guest(name):
            notebook.keep_photos(config.FACES_DIR / name.lower())     # (class test only: they just said yes)
            face.celebrate("hearts")
            sounds.play("learned", wait=True)
            say(brain.say_line("event_face_saved", name=name))
            return True
        say(brain.say_line("event_face_failed"))
        return None
    if NO.search(answer):
        say(brain.say_line("event_face_declined"))
        return None
    return answer


RUDE_NAME = re.compile(r"\b(?:fuck\w*|shit\w*|ass|asshole|bitch\w*|dick|cock|pussy|cunt|nigg\w*|fag\w*|whore|slut|bastard|"
                       r"hitler|nazi|saddam|stalin|penis|vagina|sex|porn|retard\w*|idiot|stupid|dumb|poop)\b", re.IGNORECASE)


def guest_name(name):
    """At the event she says names out loud to a crowd: a prank name becomes "Friend"."""
    if RUDE_NAME.search(name) or (config.EVENT_MODE and not re.fullmatch(r"[^\W\d_][^\W\d_' -]{1,19}", name)):
        return "Friend"
    return name


WAKE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in config.WAKE_WORDS) + r")\b", re.IGNORECASE)


def sleep_until_woken():
    """
    Sleep mode (phase 5): eyes shut, slow breathing, z z z, until someone wakes her.
    Wakes on: any key in her window, Enter, any typed line, or (LISTEN_MODE "auto")
    speech with a wake word ("hey", "eidith"...), so background noise doesn't wake her.
    Returns what woke her ("" for a key or Enter), or None to quit.
    """
    if config.EVENT_MODE:
        return wait_for_visitor()
    print(f"({config.ROBOT_NAME} is asleep. Press any key in her window, Enter, or type to wake her.)")
    face.set_sleeping(True)
    sounds.play("sleep")
    auto = config.LISTEN_MODE == "auto" and ears.ready
    # A face wakes her, but only one that ARRIVES: whoever just said bye is still in
    # front of the camera, and shouldn't wake her right away
    someone_there = camera.sees_face()
    while True:
        if not camera.sees_face():
            someone_there = False
        elif not someone_there and camera.sees_face(config.CAMERA_WAKE_SECONDS):
            print("(she sees someone)")
            text = ""
            break
        if auto and _inbox.empty():
            heard = hear(give_up_after=1.0, announce=False)
            if heard and WAKE.search(heard):
                text = heard
                break
            continue
        try:
            text = _inbox.get(timeout=0.2)
        except queue.Empty:
            continue
        if text is None:
            raise EOFError
        break
    face.set_sleeping(False)
    if wants_to_quit(text):
        return None
    sounds.play("wake", wait=True)
    return text


def still_to_answer(text):
    """What woke her, if it's more than a wake-up call: "hey eidith what's 2+2" -> answer it."""
    rest = re.sub(r"[^a-z0-9' ]", " ", WAKE.sub(" ", text or "").lower()).split()
    return text if len(rest) >= 2 else None


def still_them(brain, name):
    """She woke up in the middle of a chat with `name`: is it still them?
    The camera checks first; if it can't tell, she asks. Anything but a yes = someone new."""
    if camera.ready:
        end = time.monotonic() + 3
        while not camera.sees_face(0.3) and time.monotonic() < end:
            time.sleep(0.1)
        if camera.sees_face():
            seen, distance = camera.recognize()
            if seen and seen.lower() == name.lower() and distance <= config.FACE_MATCH_DISTANCE:
                return True
            if camera.knows(name):                    # she knows their face, and this isn't it
                return False
    say(brain.say_line("still_you", name=name))
    answer = listen(timeout=30)
    return answer is None or bool(YES.search(answer))   # no answer: probably still them


def recognize(brain):
    """Someone in front of the camera whose face she learned? Returns their name, or None.
    (Not sure = None: then she asks the name, better than calling someone the wrong name.)"""
    global _recognized
    if not camera.ready:
        return None
    # the camera may have just started (or she just woke up): give it a moment to find a face
    end = time.monotonic() + 3
    while not camera.sees_face(0.3) and time.monotonic() < end:
        time.sleep(0.1)
    if not camera.sees_face():
        return None
    name, distance = camera.recognize()
    if not name or not brain.memory.knows(name) or distance > config.FACE_MATCH_DISTANCE:
        return None
    name = brain.memory.people[name.lower()]["name"]
    print(f"(face: {name}, distance {distance:.0f})")
    if distance > config.FACE_SURE_DISTANCE:          # probably them: ask, never assume
        say(brain.say_line("face_maybe", name=name))
        answer = listen(timeout=30)
        if not answer or not YES.search(answer):
            other = brain.extract_name(answer) if answer else None
            if other and other.lower() != name.lower():
                return other                          # "no, I'm Sara": no need to ask again
            return None                               # "no": she asks the name as usual
        camera.learn_more(name)                       # they said yes: learn this face a bit better
        _recognized = "confirmed"                     # "Yay, I knew it!" (not "facial recognition says... it's you")
        return name
    camera.learn_more(name)                           # sure: learn this face a bit better
    _recognized = "sure"
    return name


def offer_to_remember_face(brain, name):
    """Ask (once per person) if she may remember their face. Only a clear yes saves photos.
    Returns their answer if it wasn't a yes/no (it's then a normal message), else None."""
    brain.user["face_asked"] = True
    brain.memory.save()
    say(brain.say_line("face_offer"))
    answer = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
    if answer is None or wants_to_quit(answer):
        return answer
    face.you_said(answer)
    if about_the_offer(answer):
        say(brain.say_line("face_offer_explain"))   # "what do you need it for?" / "is it safe?"
        answer = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
        if answer is None or wants_to_quit(answer):
            return answer
        face.you_said(answer)
    if YES.search(answer):
        say(brain.say_line("face_hold_still"))
        photos = camera.enroll(name)
        print(f"(saved {photos} face photos)")
        if photos >= config.FACE_PHOTOS // 2:
            face.celebrate("hearts")
            sounds.play("learned", wait=True)
            say(brain.say_line("face_saved"))
        else:
            say(brain.say_line("face_failed"))
            brain.user["face_asked"] = False          # ask again next time
            brain.memory.save()
        return None
    if NO.search(answer):
        say(brain.say_line("face_declined"))
        return None
    return answer


LAUGH_WORDS = re.compile(r"\b(?:lol|lmao|haha+|hehe+|xd|lmfao|jk)\b|[:;]-?[)dp]", re.IGNORECASE)
ABOUT_OFFER = re.compile(r"\b(?:why|what for|safe|privacy|private|where|who (?:can|will) see|delete|online|internet|"
                         r"what do you (?:need|want|do)|how long|creepy)\b", re.IGNORECASE)
YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|ya|sure|ok|okay|of course|go ahead|why not|alright|do it|please|fine)\b",
                 re.IGNORECASE)
NO = re.compile(r"^\W*(?:no|nope|nah|no thanks|don'?t|never|not now|i'?d rather not|maybe later)\b", re.IGNORECASE)


def about_the_offer(answer):
    """"why?", "is it safe?": about her face offer. "what is 2 plus 2" is a new question: she answers it."""
    if YES.search(answer) or NO.search(answer) or not ABOUT_OFFER.search(answer):
        return False
    return len(answer.split()) <= 4 or bool(re.search(r"\b(?:it|that|this|photos?|pictures?|face|them|my)\b", answer, re.IGNORECASE))


NOT_NAMES = re.compile(r"^\W*(?:what|who|why|how|when|where|which|huh|me|you|nothing|nobody|no one)\W*$", re.IGNORECASE)


def not_a_bare_name(brain, text):
    """'whats up', 'hello there', 'good morning': clearly something else, so not a name."""
    words = text.split()
    if NOT_NAMES.match(text):                # "what?" was saved as a person called "What"
        return True
    if brain.is_slang(text) and text.strip().lower() not in CAN_BE_NAME:    # "bruh", "wsg", "bet": nobody's name
        return True
    if len(words) > 2:
        return False                         # longer messages need "my name is" anyway
    tag, confidence = brain.classify(text)
    return tag not in ("name", "out_of_scope", "trivia") and confidence >= 0.75


def worth_answering(brain, text):
    """Something to answer after hello: a question or a sum ("what is a for loop", "whats 2+2")."""
    if not text or brain.extract_name(text):
        return False
    rest = re.sub(r"^(?:hey|hi|hello|ok|okay|so|um|eidith|edith)[\s,!]+", "", text.strip(), flags=re.IGNORECASE)
    rest = re.sub(r"^(?:hey|hi|hello|eidith|edith)[\s,!]+", "", rest, flags=re.IGNORECASE)
    from skills import is_math_question
    return bool(looks_like_question(rest) or is_math_question(rest) or rest.endswith("?"))


def identify_user(brain, first=None):
    """
    Find out who we're talking to. Returns (name, question), or (None, None) to quit.
    question: something they asked BEFORE giving their name ("what is a for loop?"),
    so it gets answered right after hello instead of being forgotten.
    first: what woke her up ("hi i'm sami": no need to ask the name).
    Phase 1: ask and type it. Later: recognize the face with the camera.
    """
    face.clear_chat()                        # a new person starts with an empty chat panel
    question = None
    if first:
        notebook.before_name(first)
        name = brain.extract_name(first)
        if name:
            return guest_name(brain.memory.closest(name) if _spoken else name), None
        if worth_answering(brain, first):
            question = first                 # "hey eidith whats 2+2": answered right after hello
    global _event_face
    looked = False                           # event mode: has she checked the face of whoever is talking?
    if config.EVENT_MODE:                    # (a face she greeted on the "Come say hi!" screen)
        known, _event_face = _event_face, None
        if not known and first:
            looked = camera.ready and camera.sees_face()
            known, instead = event_who_is_talking(brain)
            if instead and wants_to_quit(instead):
                return None, None
            if instead and worth_answering(brain, instead):
                question = instead
    else:
        known = recognize(brain)
    if known:
        return known, question
    say(brain.say_line("ask_name"))
    while True:
        text = listen(timeout=config.IDLE_TIMEOUT_SECONDS if config.SLEEP_MODE else None)
        if text is None:                 # nobody came: nap until someone does
            text = sleep_until_woken()
            if text is None:
                return None, None
            if config.EVENT_MODE and _event_face:
                known, _event_face = _event_face, None
                return known, None
            if config.EVENT_MODE:            # someone talks after the break: maybe somebody else now
                looked = camera.ready and camera.sees_face()
                known, instead = event_who_is_talking(brain)
                if instead and wants_to_quit(instead):
                    return None, None
                if known:
                    return known, text if worth_answering(brain, text) else None
            say(brain.say_line("ask_name") if config.EVENT_MODE else brain.say_line("wake_up") + " " + brain.say_line("ask_name"))
            if not still_to_answer(text) and not brain.extract_name(text):
                continue
        if wants_to_quit(text):
            return None, None
        if not text:
            continue
        notebook.before_name(text)
        face.you_said(text)
        # a bare word is a name only if it isn't something else she clearly understands:
        # "whats up" at hello was saved as a person called "Whats"
        bare = LAUGH_WORDS.sub(" ", text).strip(" ,.!?") or text      # "zaid lol" -> "zaid"
        name = brain.extract_name(text) or brain.extract_name(bare, allow_bare=not not_a_bare_name(brain, bare))
        if name:
            # Whisper may write "Sarah" today and "Sara" tomorrow: same person
            name = brain.memory.closest(name) if _spoken else name
            if camera.knows(name) and camera.sees_face():
                camera.learn_more(name)               # she didn't recognize them: learn the face better
            return guest_name(name), question
        if worth_answering(brain, text):
            question = text                  # answer it once we know who's asking
        if config.EVENT_MODE:                # asked once: nobody at an event wants a form to fill in
            if not looked:                   # nobody was in view before: look once before "Friend"
                known, instead = event_who_is_talking(brain)
                if instead and wants_to_quit(instead):
                    return None, None
                if known:
                    return known, question
            return "Friend", question
        tag, confidence = brain.classify(text)
        if tag == "greeting" and confidence >= 0.7:
            say(brain.say_line("name_after_hi"))     # "whats up" -> "Hey! But who are you?"
        else:
            say(brain.say_line("name_missing"))


def safe_respond(brain, text):
    """brain.respond, but a bug in the brain never ends the demo: she says her brain
    hiccuped and keeps going. The error is printed (and saved) so it can be fixed later."""
    try:
        return brain.respond(text)
    except Exception:
        import traceback
        from brain import Reply
        trace = traceback.format_exc()
        print(f"\n[brain error, she kept going]\n{trace}")   # (only the code's error, see below)
        try:
            where = config.EVENT_ERRORS_FILE if config.EVENT_MODE else config.ERRORS_FILE
            said = "(a visitor's message, not saved)" if config.EVENT_MODE and not config.CLASS_TEST else repr(text)
            where = config.CLASS_TEST_DIR / "errors.txt" if config.CLASS_TEST else where
            with open(where, "a", encoding="utf-8") as log:
                log.write(f"--- {time.strftime('%Y-%m-%d %H:%M')} message: {said}\n{trace}\n")
        except OSError:
            pass
        brain.pending = None
        return Reply(brain.say_line("brain_hiccup"), "confused", 0.0, "fallback")


def show_debug(reply):
    close = f"  closeness: {reply.closeness:.2f}" if reply.closeness is not None else ""
    if reply.source == "fallback":
        print(f"   [guess: {reply.intent}  confidence: {reply.confidence:.2f}{close}  -> not understood, fallback]")
    elif reply.source == "knowledge":
        print(f"   [knowledge base  match score: {reply.confidence:.2f}]")
    else:
        print(f"   [{reply.source}: {reply.intent}  confidence: {reply.confidence:.2f}{close}]")


def chat_with(brain, name, question=None):
    """One person's conversation. Returns False if the program should quit,
    "next" if someone else wants to talk, True when they left (then she sleeps)."""
    global _recognized, _handoff
    welcome = brain.start_session(name)
    notebook.start(name)
    if _recognized and config.EVENT_MODE:     # only their name: never what they talked about
        key = ("event_presenter" if _recognized == "presenter"       # (a face saved before isn't "you came back")
               else "event_face_saved" if camera.is_known(name) else "event_face_back")
        welcome = brain.say_line(key, name=name)
        face.celebrate("sparks")
        _recognized = False
    if _recognized:                   # she knew the face: "Wait, I know that face! Ali! You're back!"
        key = "face_confirmed" if _recognized == "confirmed" else "face_known"
        welcome = brain.say_line(key) + " " + welcome
        face.celebrate("sparks")      # she knows you!
        _recognized = False
    say(welcome)
    # May she remember this face? Asked once, when she isn't waiting for an answer to something else
    ask_face = (config.ASK_TO_REMEMBER_FACE and camera.ready and not camera.knows(name)
                and not brain.user.get("face_asked"))
    text = question                   # asked before saying their name: answer it now
    guest_offer = (config.EVENT_MODE and camera.ready and name != "Friend"
                   and name.lower() != config.EVENT_PRESENTER and not camera.is_guest(name) and not camera.is_known(name))
    answered = 0
    while True:
        # Someone who shared something heavy never gets a party trick, for the rest of this visit
        if guest_offer and (brain._sad_moment() or any(k in brain.context.mentions for k in HEAVY_MOMENTS)):
            guest_offer = False
        if guest_offer and text is None and answered >= config.EVENT_FACE_OFFER_AFTER \
                and (not brain.pending or answered >= 4) and camera.sees_face():
            guest_offer, brain.pending = False, None       # (never during a hard conversation)
            result = offer_guest_face(brain, name)
            if result is True:        # saved: now they walk away and come back
                brain.end_session()
                print()
                return True
            if result is not None and wants_to_quit(result):
                return False
            text = result or None
            continue
        # (asked right after hello, or later once a face shows up: her line before it may
        #  end with a question, so the offer starts with "Oh, and..." in intents.json)
        if text is None and ask_face and camera.sees_face():
            ask_face = False
            text = offer_to_remember_face(brain, name)
            if text is not None and wants_to_quit(text):
                return False
            if text == "":
                text = None
            continue
        if text is None:
            text = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
            if text is None:          # silence: they probably walked away
                say(brain.say_line("idle_goodbye"))
                break
        if not text:
            text = None
            continue
        if wants_to_quit(text):
            return False
        face.you_said(text)
        face.set_thinking()           # eyes look up while the brain works
        brain.by_voice = _spoken                # misheard speech: she asks again instead of guessing
        reply = safe_respond(brain, text)
        notebook.exchange(text, reply, _spoken)
        if brain.just_learned:
            face.celebrate("sparks")
            sounds.play("learned", wait=True)
        if question and text == question:
            say(brain.say_line("question_from_before") + " " + reply.text, reply)
            question = None
        else:
            say(reply.text, reply)
        text = None
        answered += 1
        if reply.intent == "face_request" and camera.ready:     # "remember my face": the offer, right now
            text = offer_guest_face(brain, name) if config.EVENT_MODE else offer_to_remember_face(brain, name)
            guest_offer = False
            if text is True:
                brain.end_session()
                print()
                return True
            if text is not None and wants_to_quit(text):
                return False
            text = text or None
            continue
        if reply.intent == "forget_me" and reply.end_conversation:
            camera.forget(name)       # "forget me" deletes her face photos too
            notebook.forget()         # (class test: their chat and photos too)
        if reply.intent == "forget_face":
            camera.forget(name)       # "delete my photos": only the face photos
            notebook.forget_photos()
            brain.user["face_asked"] = True       # and don't ask again
            brain.memory.save()
        if reply.end_conversation:    # goodbye, or someone else wants to talk
            brain.end_session()
            print()
            return "next" if reply.intent == "new_person" or not config.SLEEP_MODE else True
        if reply.sleep and config.EVENT_MODE:     # "go to sleep": the next visitor's turn
            brain.end_session()
            print()
            return True
        if reply.sleep:               # "go to sleep": nap, then carry on, IF it's still the same person
            woke = sleep_until_woken()
            if woke is None:
                return False
            named = brain.extract_name(woke) if woke else None
            if (named and named.lower() != name.lower()) or not still_them(brain, name):
                # someone else woke her (a real test: she kept calling the new person "Dott")
                _handoff = woke if named else None
                brain.end_session()
                print()
                if not named:
                    say(brain.say_line("someone_new"))
                return "next"
            text = still_to_answer(woke)      # "hey eidith, what's 5 times 6?" -> a quick hi, then the answer
            say(brain.say_line("wake_up_quick" if text else "wake_up_same"))
    brain.end_session()
    print()
    return True


def no_way_to_talk(problem):
    """Started from the shortcut, but her window couldn't open: say so in a message box
    (there's no terminal to print to)."""
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"{config.ROBOT_NAME} couldn't open her window:\n{problem}\n\n"
                                               f"Details: {RUN_LOG}", config.ROBOT_NAME, 0x10)
    except Exception:
        pass


def without_a_terminal():
    """Started from the desktop shortcut (pythonw.exe): there is no terminal, so print()
    has nowhere to go. Everything printed (and any error) goes to data/last_run.log instead,
    rewritten on every start. It's in .gitignore: it has the conversation in it."""
    if os.path.basename(sys.executable).lower().startswith("pythonw"):
        sys.stdin = None                    # pythonw = the shortcut: the window is the only keyboard
    if config.EVENT_MODE and (sys.stdout is None or sys.stderr is None):
        nothing = open(os.devnull, "w", encoding="utf-8", errors="replace")   # visitors' words are never written anywhere
        sys.stdout = sys.stdout or nothing
        sys.stderr = sys.stderr or nothing
    if sys.stdout is None or sys.stderr is None:
        log = open(RUN_LOG, "w", encoding="utf-8", errors="replace", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


RUN_LOG = (config.EVENT_DIR if config.EVENT_MODE else config.DATA_DIR) / "last_run.log"   # (event: deleted at exit)
LOG_WINDOW = "--log" in sys.argv     # started from the desktop shortcut: the terminal is her log window


def name_the_log_window():
    """The shortcut opens a terminal next to her window: call it what it is."""
    if LOG_WINDOW and os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f"{config.ROBOT_NAME} - log (what she hears, thinks and says)")
        except Exception:
            pass


def run():
    global voice, ears, sounds, brain_lines, feeling, _handoff
    sys.stdout.reconfigure(errors="replace")   # never crash on emoji the console can't show
    # The window opens FIRST, so you see her right away (thinking dots, "starting up")
    # while the brain, voice and ears load (that takes a few seconds)
    face.loading = face.thinking = True
    if not face.start(on_quit=lambda: _inbox.put(SHUTDOWN if config.EVENT_MODE else config.QUIT_WORDS[0]),   # Esc / close window = quit
                      on_talk=lambda: _inbox.put(""),                       # space bar = push to talk
                      on_text=typed_in_window):                             # the chat box in her window
        print(f"[face off] {face.problem}")
        if sys.stdin is None:               # no window AND no terminal: nobody could talk to her
            no_way_to_talk(face.problem)
            return
    memory = Memory(config.MEMORY_FILE)
    brain = Brain(memory)
    voice = Voice()
    sounds = Sounds(voice)
    ears = Ears()
    brain_lines = brain.say_line
    feeling = brain.composer.feeling
    face.level = voice.level                 # the mouth follows her voice
    face.loading = face.thinking = False
    threading.Thread(target=_read_keyboard, daemon=True).start()
    if ears.ready:
        print(f"[ears on] Whisper {ears.model_name} on the {ears.device_name}")
    if ears.ready and config.LISTEN_MODE == "auto":
        how = "Just talk (or type)"
    elif ears.ready:
        how = "Press Enter on an empty line to TALK, or type"
    else:
        how = "Type to talk"
        print(f"[ears off] {ears.problem}")
    brain.can_hear = ears.ready              # so "can you hear me?" gets the true answer
    face.can_talk = ears.ready
    face.on_flag = notebook.flag
    notebook.note(f"microphone: {getattr(ears, 'mic_name', 'none')} ({getattr(ears, 'channels', '?')} channels, "
                  f"{getattr(ears, 'rate', '?')} Hz), Whisper on the {getattr(ears, 'device_name', '?')}")
    if camera.start():
        face.look = camera.look              # her eyes follow your face
        if config.EVENT_MODE:
            face.preview = camera.preview    # the live "what I see" panel
            face.on_presenter = lambda: _inbox.put(PRESENTER)
            face.on_relearn = lambda: _inbox.put(RELEARN)

            def expire_faces():              # guest photos are deleted on time, even if nobody's around
                while True:
                    time.sleep(10)
                    try:
                        camera.expire_guests()
                    except Exception as error:
                        print(f"[camera] {error}")
            threading.Thread(target=expire_faces, daemon=True).start()
        brain.can_see, brain.sees_face = True, camera.sees_face
        known = ", ".join(camera._names) or "nobody yet"
        print(f"[camera on] camera {config.CAMERA_INDEX}. Faces she knows: {known}")
    else:
        print(f"[camera off] {camera.problem}")
        notebook.note(f"camera off: {camera.problem}")
    print(f"--- {config.ROBOT_NAME} is online. {how}. Type 'quit' to exit. ---\n")

    woke = None
    if config.EVENT_MODE:
        print(f"(CLASS TEST: chats are saved to {config.CLASS_TEST_DIR}. Secret exit: Ctrl+Shift+Q)" if config.CLASS_TEST
              else "(EVENT MODE: guests only, nothing is saved. Secret exit: Ctrl+Shift+Q)")
        woke = wait_for_visitor()
        if woke is None:
            say(brain.say_line("shutdown"))
            return
    while True:                       # one loop = one person
        name, question = identify_user(brain, woke)
        if name is None:
            break
        _handoff = None
        result = chat_with(brain, name, question)
        if config.EVENT_MODE:         # the guest is forgotten: the next "Ali" is a new person
            brain.memory.people.clear()
            brain.memory.save()
        if result is False:
            break
        woke = _handoff                # "hi im sara" woke her mid-nap: Sara's turn now
        if result is True:            # they left: sleep until the next person wakes her
            woke = sleep_until_woken()
            if woke is None:
                break
            if not config.EVENT_MODE:
                say(brain.say_line("wake_up"))
    say(brain.say_line("shutdown"))


if __name__ == "__main__":
    without_a_terminal()
    name_the_log_window()
    try:
        run()
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or closed input
        print(f"\n{config.ROBOT_NAME}: Whoa, okay, shutting down! Bye!")
    except Exception:                       # a real error: show it (os._exit below would hide it)
        import traceback
        traceback.print_exc()
        if config.EVENT_MODE:
            with open(config.EVENT_ERRORS_FILE, "a", encoding="utf-8") as log:
                log.write(f"--- {time.strftime('%Y-%m-%d %H:%M')} she stopped\n{traceback.format_exc()}\n")
        exit_code = 1
    finally:
        face.close()
        camera.close()
        if config.EVENT_MODE:               # nothing a visitor said stays on the laptop
            sys.stdout.flush()
            if sys.stdout is not sys.__stdout__:
                sys.stdout = sys.stderr = open(os.devnull, "w")
            import shutil
            config.EVENT_LOCK.close()
            shutil.rmtree(config.EVENT_DIR, ignore_errors=True)
        # Exit for sure: with Whisper AND her GPT on the graphics card, Python sometimes waited
        # forever at exit (two CUDA libraries shutting down). A save still running gets a moment.
        for thread in threading.enumerate():
            if thread is not threading.current_thread() and not thread.daemon:
                thread.join(timeout=10)
        sys.stdout.flush()
        sys.stderr.flush()
        if LOG_WINDOW and globals().get("exit_code", 0):
            try:                            # the log window would close at once: keep the error readable
                input("\nSomething went wrong (above). Press Enter to close this window.")
            except Exception:
                pass
        os._exit(globals().get("exit_code", 0))
