"""
make_shortcut.py - puts an "Eidith" icon on the Windows desktop.

Double-click it and she starts: her window opens full screen, plus a terminal
window with her log (what she hears, the intent she picked, how sure she was,
what she says). Handy for testing; close-up demo without it: --no-log.

How it works:
1. Draws her face (two glowing eyes + a smile) with pygame and saves it as
   eidith.ico. An .ico file is a tiny header followed by a normal PNG picture.
2. Asks Windows (PowerShell's WScript.Shell) to make a shortcut that runs
   "python.exe main.py --log". --log tells main.py the terminal is a log
   window: it gets a title, and stays open after an error so you can read it.
   With --no-log the shortcut uses pythonw.exe instead - the Python that
   opens NO terminal; main.py then writes its messages to data/last_run.log.

Run it with the Python you want her to use (the GPU one):
    C:\\Users\\alawy\\venvs\\eidith-gpu\\Scripts\\python.exe tools\\make_shortcut.py           (with the log)
    C:\\Users\\alawy\\venvs\\eidith-gpu\\Scripts\\python.exe tools\\make_shortcut.py --no-log  (no terminal)
"""
import io
import os
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
import config

ICON = config.BASE_DIR / "eidith.ico"


def draw_icon(size=256):
    """Her face on a dark rounded square."""
    pygame.init()
    image = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.rect(image, (8, 14, 22), image.get_rect(), border_radius=size // 5)
    pygame.draw.rect(image, (*config.FACE_COLOR, 120), image.get_rect(), 3, border_radius=size // 5)
    for side in (-1, 1):                                       # the two eyes
        eye = pygame.Rect(0, 0, size * 0.22, size * 0.32)
        eye.center = (size / 2 + side * size * 0.19, size * 0.42)
        glow = eye.inflate(size * 0.06, size * 0.06)
        pygame.draw.rect(image, (*config.FACE_COLOR, 60), glow, border_radius=int(glow.w * 0.4))
        pygame.draw.rect(image, config.FACE_COLOR, eye, border_radius=int(eye.w * 0.4))
        pygame.draw.circle(image, (255, 255, 255), (eye.x + eye.w * 0.32, eye.y + eye.h * 0.25), size * 0.025)
    smile = pygame.Rect(0, 0, size * 0.26, size * 0.16)        # the smile: the bottom of an oval
    smile.center = (size / 2, size * 0.66)
    pygame.draw.arc(image, config.FACE_COLOR, smile, 3.4, 6.0, max(3, size // 28))
    return image


def save_ico(image, path):
    """An .ico file = a 6-byte header + one 16-byte entry + the PNG bytes."""
    png = io.BytesIO()
    pygame.image.save(image, png, "icon.png")
    data = png.getvalue()
    header = struct.pack("<HHH", 0, 1, 1)                      # reserved, type 1 = icon, 1 picture
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(data), 6 + 16)   # 0 = 256 pixels
    path.write_bytes(header + entry + data)


def make_shortcut(log=True, event=False, class_test=False):
    if class_test:                                                             # keeps chats, to fix her after
        python, args = Path(sys.executable).with_name("pythonw.exe"), "--classtest"
    elif event:                                                                # for strangers: no terminal
        python, args = Path(sys.executable).with_name("pythonw.exe"), "--event"
    elif log:
        python, args = Path(sys.executable).with_name("python.exe"), "--log"    # + a log terminal
    else:
        python, args = Path(sys.executable).with_name("pythonw.exe"), ""        # same Python, no terminal
    if not python.exists():
        raise SystemExit(f"{python.name} not found next to {sys.executable}")
    desktop = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                             capture_output=True, text=True).stdout.strip()
    label = " Class Test" if class_test else " Event" if event else ""
    link = Path(desktop) / f"{config.ROBOT_NAME}{label}.lnk"
    script = (f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{link}');"
              f"$s.TargetPath = '{python}';"
              f"$s.Arguments = '\"{config.BASE_DIR / 'main.py'}\" {args}';"
              f"$s.WorkingDirectory = '{config.BASE_DIR}';"
              f"$s.IconLocation = '{ICON},0';"
              f"$s.Description = 'Start {config.ROBOT_NAME}';"
              f"$s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    return link


if __name__ == "__main__":
    save_ico(draw_icon(), ICON)
    print(f"icon: {ICON}")
    print(f"shortcut: {make_shortcut(log='--no-log' not in sys.argv)}")
    print(f"event shortcut: {make_shortcut(event=True)}")
    print(f"class test shortcut: {make_shortcut(class_test=True)}")
    print("Double-click it to start her. Right-click it -> 'Pin to taskbar' / 'Pin to Start' works too.")
