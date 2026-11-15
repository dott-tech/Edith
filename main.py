"""
main.py - starts Eidith and runs the conversation loop.

One run of the program can talk to many people, one after another.
A conversation ends when:
- the person says goodbye,
- they say someone else wants to talk ("switch person", "meet my friend"),
- they say nothing for IDLE_TIMEOUT_SECONDS (they probably walked away).
Then Eidith asks who's next. Typing 'quit' closes the program.

Phase 2: you type, Eidith answers in text AND out loud.
Later phases swap listen() for the microphone and identify_user() for
the camera, without touching the brain.
"""
import queue
import sys
import threading
import time

import config
from brain import Brain
from memory import Memory
from voice import Voice

# Typed lines arrive here from a background thread (see _read_keyboard).
_inbox = queue.Queue()
voice = None   # created in run()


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
    voice.speak(text)   # waits until she's finished talking


def listen(timeout=None):
    """
    Wait for the person to say something.
    Returns the text, or None if `timeout` seconds pass in silence.
    Phase 3 will use the microphone instead of the keyboard.
    """
    print("You: ", end="", flush=True)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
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
        return text


def wants_to_quit(text):
    return text.lower() in config.QUIT_WORDS


def identify_user(brain):
    """
    Find out who we're talking to. Returns their name, or None to quit.
    Phase 1: ask and type it. Later: recognize the face with the camera.
    """
    say(brain.say_line("ask_name"))
    while True:
        text = listen()               # wait as long as it takes for someone to come
        if wants_to_quit(text):
            return None
        name = brain.extract_name(text, allow_bare=True)
        if name:
            return name
        say(brain.say_line("name_missing"))


def show_debug(reply):
    close = f"  closeness: {reply.closeness:.2f}" if reply.closeness is not None else ""
    if reply.source == "fallback":
        print(f"   [guess: {reply.intent}  confidence: {reply.confidence:.2f}{close}  -> not understood, fallback]")
    elif reply.source == "knowledge":
        print(f"   [knowledge base  match score: {reply.confidence:.2f}]")
    else:
        print(f"   [{reply.source}: {reply.intent}  confidence: {reply.confidence:.2f}{close}]")


def chat_with(brain, name):
    """One person's conversation. Returns False if the program should quit."""
    say(brain.start_session(name))
    while True:
        text = listen(timeout=config.IDLE_TIMEOUT_SECONDS)
        if text is None:              # silence: they probably walked away
            say(brain.say_line("idle_goodbye"))
            break
        if not text:
            continue
        if wants_to_quit(text):
            return False
        reply = brain.respond(text)
        say(reply.text, reply)
        if reply.end_conversation:    # goodbye, or someone else wants to talk
            break
    brain.end_session()
    print()
    return True


def run():
    global voice
    sys.stdout.reconfigure(errors="replace")   # never crash on emoji the console can't show
    memory = Memory(config.MEMORY_FILE)
    brain = Brain(memory)
    voice = Voice()
    threading.Thread(target=_read_keyboard, daemon=True).start()
    print(f"--- {config.ROBOT_NAME} is online. Type 'quit' to exit. ---\n")

    while True:                       # one loop = one person
        name = identify_user(brain)
        if name is None or not chat_with(brain, name):
            break
    say(brain.say_line("shutdown"))


if __name__ == "__main__":
    try:
        run()
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or closed input
        print(f"\n{config.ROBOT_NAME}: Whoa, okay, shutting down! Bye!")
