"""
main.py - starts Eidith and runs the conversation loop.

One run of the program can talk to many people, one after another.
A conversation ends when:
- the person says goodbye,
- they say someone else wants to talk ("switch person", "meet my friend"),
- they say nothing for IDLE_TIMEOUT_SECONDS (they probably walked away).
Then Eidith asks who's next. Typing 'quit' closes the program.

Phase 2: Eidith answers in text AND out loud.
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
Phase 6 will swap identify_user() for the camera, without touching the brain.
"""
import queue
import re
import sys
import threading
import time

import config
from brain import Brain, looks_like_question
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
feeling = lambda text: "neutral"   # brain.composer.feeling, for the face's expression
brain_lines = None   # brain.say_line, for "I didn't catch that"
_ear_errors = 0
_spoken = False      # was the last thing the person said spoken (not typed)?


def _read_keyboard():
    """
    Runs in a background thread and puts every typed line into the inbox.
    Why? Python's input() waits forever, but Eidith needs to notice when
    nobody has said anything for a while. With the inbox, the main loop
    can wait with a time limit. This works the same on Windows and on the Pi.
    """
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
    voice.speak(text)   # waits until she's finished talking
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
            if deadline is not None and time.monotonic() > deadline:
                print()
                return None
            continue
        if text is None:
            raise EOFError   # input closed: shut down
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


def hear(give_up_after=None, announce=True):
    """Push to talk: record until you're quiet (or press Enter), then speech -> text."""
    global _ear_errors, _spoken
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
    return text.lower() in config.QUIT_WORDS


WAKE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in config.WAKE_WORDS) + r")\b", re.IGNORECASE)


def sleep_until_woken():
    """
    Sleep mode (phase 5): eyes shut, slow breathing, z z z, until someone wakes her.
    Wakes on: any key in her window, Enter, any typed line, or (LISTEN_MODE "auto")
    speech with a wake word ("hey", "eidith"...), so background noise doesn't wake her.
    Returns what woke her ("" for a key or Enter), or None to quit.
    """
    print(f"({config.ROBOT_NAME} is asleep. Press any key in her window, Enter, or type to wake her.)")
    face.set_sleeping(True)
    sounds.play("sleep")
    auto = config.LISTEN_MODE == "auto" and ears.ready
    while True:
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


def identify_user(brain, first=None):
    """
    Find out who we're talking to. Returns (name, question), or (None, None) to quit.
    question: something they asked BEFORE giving their name ("what is a for loop?"),
    so it gets answered right after hello instead of being forgotten.
    first: what woke her up ("hi i'm sami": no need to ask the name).
    Phase 1: ask and type it. Later: recognize the face with the camera.
    """
    question = None
    if first:
        name = brain.extract_name(first)
        if name:
            return (brain.memory.closest(name) if _spoken else name), None
        if looks_like_question(first):
            question = first
    say(brain.say_line("ask_name"))
    while True:
        text = listen(timeout=config.IDLE_TIMEOUT_SECONDS if config.SLEEP_MODE else None)
        if text is None:                 # nobody came: nap until someone does
            text = sleep_until_woken()
            if text is None:
                return None, None
            say(brain.say_line("wake_up") + " " + brain.say_line("ask_name"))
            if not still_to_answer(text) and not brain.extract_name(text):
                continue
        if wants_to_quit(text):
            return None, None
        if not text:
            continue
        face.you_said(text)
        name = brain.extract_name(text, allow_bare=True)
        if name:
            # Whisper may write "Sarah" today and "Sara" tomorrow: same person
            return (brain.memory.closest(name) if _spoken else name), question
        if looks_like_question(text):
            question = text                  # answer it once we know who's asking
        say(brain.say_line("name_missing"))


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
    say(brain.start_session(name))
    text = question                   # asked before saying their name: answer it now
    while True:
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
        reply = brain.respond(text)
        if brain.just_learned:
            sounds.play("learned", wait=True)
        if question and text == question:
            say(brain.say_line("question_from_before") + " " + reply.text, reply)
            question = None
        else:
            say(reply.text, reply)
        text = None
        if reply.end_conversation:    # goodbye, or someone else wants to talk
            brain.end_session()
            print()
            return "next" if reply.intent == "new_person" or not config.SLEEP_MODE else True
        if reply.sleep:               # "go to sleep": nap, then carry on with the same person
            woke = sleep_until_woken()
            if woke is None:
                return False
            text = still_to_answer(woke)      # "hey eidith, what's 5 times 6?" -> a quick hi, then the answer
            say(brain.say_line("wake_up_quick" if text else "wake_up_same"))
    brain.end_session()
    print()
    return True


def run():
    global voice, ears, sounds, brain_lines, feeling
    sys.stdout.reconfigure(errors="replace")   # never crash on emoji the console can't show
    memory = Memory(config.MEMORY_FILE)
    brain = Brain(memory)
    voice = Voice()
    sounds = Sounds(voice)
    ears = Ears()
    brain_lines = brain.say_line
    feeling = brain.composer.feeling
    face.level = voice.level                 # the mouth follows her voice
    if not face.start(on_quit=lambda: _inbox.put(config.QUIT_WORDS[0]),   # Esc / close window = quit
                      on_talk=lambda: _inbox.put("")):                      # space bar = push to talk
        print(f"[face off] {face.problem}")
    threading.Thread(target=_read_keyboard, daemon=True).start()
    if ears.ready and config.LISTEN_MODE == "auto":
        how = "Just talk (or type)"
    elif ears.ready:
        how = "Press Enter on an empty line to TALK, or type"
    else:
        how = "Type to talk"
        print(f"[ears off] {ears.problem}")
    brain.can_hear = ears.ready              # so "can you hear me?" gets the true answer
    print(f"--- {config.ROBOT_NAME} is online. {how}. Type 'quit' to exit. ---\n")

    woke = None
    while True:                       # one loop = one person
        name, question = identify_user(brain, woke)
        if name is None:
            break
        result = chat_with(brain, name, question)
        if result is False:
            break
        woke = None
        if result is True:            # they left: sleep until the next person wakes her
            woke = sleep_until_woken()
            if woke is None:
                break
            say(brain.say_line("wake_up"))
    say(brain.say_line("shutdown"))


if __name__ == "__main__":
    try:
        run()
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or closed input
        print(f"\n{config.ROBOT_NAME}: Whoa, okay, shutting down! Bye!")
    finally:
        face.close()
