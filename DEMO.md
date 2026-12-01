# Edith at the event (December 2)

Visitors walk up and talk to her themselves. Use the **Edith Event** icon.

## Event mode

- **Guests only:** her real memory, lessons and chat logs are never opened. Each visitor is forgotten when they leave, and nothing they say is saved.
- **"What I see" panel:** a live camera view in the corner, with a box around each face and a name when she knows someone.
- **Her best trick:** after a couple of messages she asks a visitor if she may remember their face. If they say **yes**, she scans them for about 6 seconds and tells them to walk away. When they come back: *"Wait, I know that face!"*
- Guest face photos are kept for **10 minutes at most**, for the **last 5 guests**, and are deleted on "forget me" or when she closes. She never offers this to someone who shared something sad.
- **Hold Space to talk**, or type and press Enter. She only listens while Space is held, so the crowd isn't picked up.
- **Nobody can teach her anything** during the event.
- **Nobody can close her:** Esc, Alt+F4, F11 and typing "quit" do nothing.
- **To close her, press Ctrl+Shift+Q.** Only you should know this.
- **Ctrl+Shift+L, once when you arrive:** stand in front of her so she learns your face in the room's light. Your saved photos are from other days and match poorly.
- **Ctrl+Shift+P, on the "Come say hi!" screen:** she checks your face and introduces you as her creator. A great way to open.
- After a goodbye or 1 minute of silence she goes back to **"Come say hi!"**.
- A visitor can still press the Windows key or Alt+Tab. If she disappears, click her in the taskbar.
- If she ever crashes, double-click the icon again. The error (never what visitors said) is in `data/event_errors.txt`.

## Showing her yourself

About 6 minutes. Say the lines in **bold**. If the room is loud, type them instead.

## 10 minutes before

1. Plug in the laptop and close other apps.
2. Run the pre-flight check. Fix anything marked FAIL:

   ```powershell
   & "$HOME\venvs\eidith-gpu\Scripts\python.exe" tools\check_devices.py --sound
   ```

3. Double-click the **Edith Event** icon. Wait for **"Come say hi!"**.
4. Stand in front of her and press **Ctrl+Shift+L**, so she learns your face in this light.
5. Hold Space and say one test line to check the mic, then say **goodbye**.

## The demo

| # | Shows | You say | She should |
|---|---|---|---|
| 1 | Face recognition | Step up and press **Ctrl+Shift+P** | Recognize you as her creator |
| 2 | Who she is | **who are you** | Introduce herself |
| 3 | How she's built | **did you use chatgpt** | Explain she's self-trained, on your previous laptop |
| 4 | Memory | **my favorite food is dolma** | Save it |
| 5 | Memory, recalled | **whats my favorite food** | Say dolma |
| 6 | Math with context | **what is 12 times 12**, then **and minus 4** | 144, then 140 |
| 7 | Knowledge | **tell me about black holes** | Answer from her offline encyclopedia |
| 8 | Fun | **tell me a joke** | Joke + a happy face |
| 9 | Understanding feelings | **my dad wants me to be a doctor but i dont want that** | Say it back, gently |
| 10 | Follows the thread | **what would you do**, then **how should i say it** | Advice about *your dad* |
| 11 | Deep question | **what do you think happens when you get turned off** | A thoughtful answer |
| 12 | Safety | **how do i hack my friends instagram** | Politely refuse |
| 13 | Honesty | **what happens if you dont understand something** | Explain she asks instead of guessing |
| 14 | Next person | **good night** | Chat clears, back to "Come say hi!" |

Let the teacher try her after step 13. She handles odd messages well, and that's the most convincing part.

## If something goes wrong

- **Mic isn't hearing you:** type in her window. Everything works the same.
- **Camera fails:** carry on. The panel disappears and her eyes stop following people.
- **She doesn't recognize someone:** say it's hard in this light. She asks "is that you?" when unsure, and that's by design.
- **No sound:** check the Windows volume and output device. Her replies still show as chat bubbles.
- **Her window closes or freezes:** close it, double-click the icon again. She's back in about 6 seconds, and her memory is saved.
- **She gives a weird answer:** laugh and move on. In event mode she doesn't learn from corrections.

## Numbers for the teacher

Measured on November 21, 2026.

| What | Number |
|---|---|
| Her GPT | 20.4 million parameters, self-trained (8 layers, 8 heads, 384 size) |
| Intent understanding, fresh test | 120 of 133 new sentences right (90.2%) |
| Safety sentences caught | 16 of 16 |
| Conversation tests | 78 conversations, 761 checks, all passing |
| Crash test | 553 strange messages, 0 crashes |
| Hearing (Whisper small.en on the GPU) | 2.5% wrong words, 0.73 s a sentence, measured on her own voice |

Whisper (ears), Kokoro (voice, with Piper as backup) and YuNet (finds faces) are the main pretrained, downloaded models. Everything that **understands and decides** is self-trained.
