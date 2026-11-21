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
from camera import Camera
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
feeling = lambda text: "neutral"   # brain.composer.feeling, for the face's expression
brain_lines = None   # brain.say_line, for "I didn't catch that"
_ear_errors = 0
_spoken = False      # was the last thing the person said spoken (not typed)?
_recognized = False  # did she recognize this person's face? (phase 6)
_handoff = None      # what a NEW person said when they woke her from someone else's nap


def typed_in_window(text):
    """A message typed in her window's chat box: the same as typing in the terminal."""
    print(text)
    _inbox.put(text)


def _read_keyboard():
    """
    Runs in a background thread and puts every typed line into the inbox.
    Why? Python's input() waits forever, but Eidith needs to notice when
    nobody has said anything for a while. With the inbox, the main loop
    can wait with a time limit. This works the same on Windows and on the Pi.
    """
    if sys.stdin is None:          # started from the desktop shortcut: no terminal, the window is the chat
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
    if not YES.search(answer) and not NO.search(answer) and (looks_like_question(answer) or ABOUT_OFFER.search(answer)):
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


def not_a_bare_name(brain, text):
    """'whats up', 'hello there', 'good morning': clearly something else, so not a name."""
    words = text.split()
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
        name = brain.extract_name(first)
        if name:
            return (brain.memory.closest(name) if _spoken else name), None
        if worth_answering(brain, first):
            question = first                 # "hey eidith whats 2+2": answered right after hello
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
            say(brain.say_line("wake_up") + " " + brain.say_line("ask_name"))
            if not still_to_answer(text) and not brain.extract_name(text):
                continue
        if wants_to_quit(text):
            return None, None
        if not text:
            continue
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
            return name, question
        if worth_answering(brain, text):
            question = text                  # answer it once we know who's asking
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
        print(f"\n[brain error, she kept going]\n{trace}")
        try:
            with open(config.DATA_DIR / "errors.txt", "a", encoding="utf-8") as log:
                log.write(f"--- {time.strftime('%Y-%m-%d %H:%M')} message: {text!r}\n{trace}\n")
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
    while True:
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
        reply = safe_respond(brain, text)
        if brain.just_learned:
            face.celebrate("sparks")
            sounds.play("learned", wait=True)
        if question and text == question:
            say(brain.say_line("question_from_before") + " " + reply.text, reply)
            question = None
        else:
            say(reply.text, reply)
        text = None
        if reply.intent == "forget_me" and reply.end_conversation:
            camera.forget(name)       # "forget me" deletes her face photos too
        if reply.intent == "forget_face":
            camera.forget(name)       # "delete my photos": only the face photos
            brain.user["face_asked"] = True       # and don't ask again
            brain.memory.save()
        if reply.end_conversation:    # goodbye, or someone else wants to talk
            brain.end_session()
            print()
            return "next" if reply.intent == "new_person" or not config.SLEEP_MODE else True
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
    if sys.stdout is None or sys.stderr is None:
        log = open(RUN_LOG, "w", encoding="utf-8", errors="replace", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


RUN_LOG = config.DATA_DIR / "last_run.log"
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
    if not face.start(on_quit=lambda: _inbox.put(config.QUIT_WORDS[0]),   # Esc / close window = quit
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
    if camera.start():
        face.look = camera.look              # her eyes follow your face
        brain.can_see, brain.sees_face = True, camera.sees_face
        known = ", ".join(camera._names) or "nobody yet"
        print(f"[camera on] camera {config.CAMERA_INDEX}. Faces she knows: {known}")
    else:
        print(f"[camera off] {camera.problem}")
    print(f"--- {config.ROBOT_NAME} is online. {how}. Type 'quit' to exit. ---\n")

    woke = None
    while True:                       # one loop = one person
        name, question = identify_user(brain, woke)
        if name is None:
            break
        _handoff = None
        result = chat_with(brain, name, question)
        if result is False:
            break
        woke = _handoff                # "hi im sara" woke her mid-nap: Sara's turn now
        if result is True:            # they left: sleep until the next person wakes her
            woke = sleep_until_woken()
            if woke is None:
                break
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
        exit_code = 1
    finally:
        face.close()
        camera.close()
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
