"""
main.py - starts Eidith and runs the conversation loop.

Phase 1: you type, Eidith types back.
Later phases swap listen() for the microphone, say() for the speaker,
and identify_user() for the camera, without touching the brain.
"""
import config
from brain import Brain
from memory import Memory


def say(text):
    """Phase 1: print. Phase 2 will also speak it out loud."""
    print(f"{config.ROBOT_NAME}: {text}")


def listen():
    """Phase 1: read from the keyboard. Phase 3 will use the microphone."""
    return input("You: ").strip()


def wants_to_quit(text):
    return text.lower() in config.QUIT_WORDS


def identify_user(brain):
    """
    Find out who we're talking to. Returns their name, or None to quit.
    Phase 1: ask and type it. Later: recognize the face with the camera.
    """
    say(brain.say_line("ask_name"))
    while True:
        text = listen()
        if wants_to_quit(text):
            return None
        name = brain.extract_name(text, allow_bare=True)
        if name:
            return name
        say(brain.say_line("name_missing"))


def show_debug(reply):
    if reply.is_fallback:
        print(f"   [guess: {reply.intent}  confidence: {reply.confidence:.2f}  -> too low, fallback]")
    else:
        print(f"   [intent: {reply.intent}  confidence: {reply.confidence:.2f}]")


def run():
    memory = Memory(config.MEMORY_FILE)
    brain = Brain(memory)
    print(f"--- {config.ROBOT_NAME} is online. Type 'quit' to exit. ---\n")

    while True:                       # one loop = one person's conversation
        name = identify_user(brain)
        if name is None:
            break
        say(brain.start_session(name))

        while True:                   # one loop = one message
            text = listen()
            if not text:
                continue
            if wants_to_quit(text):
                say(brain.say_line("shutdown"))
                return
            reply = brain.respond(text)
            say(reply.text)
            if config.DEBUG:
                show_debug(reply)
            if reply.end_conversation:
                print()
                break                 # back to "who am I talking to?"

    say(brain.say_line("shutdown"))


if __name__ == "__main__":
    try:
        run()
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or closed input
        print(f"\n{config.ROBOT_NAME}: Whoa, okay, shutting down! Bye!")
