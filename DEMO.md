# Eidith demo script (December 2)

About 6 minutes. Say the lines in **bold**. If the room is loud, type them instead.

## 10 minutes before

1. Plug in the laptop and close other apps.
2. Run the pre-flight check. Fix anything marked FAIL:

   ```powershell
   & C:\Users\alawy\venvs\eidith-gpu\Scripts\python.exe tools\check_devices.py --sound
   ```

3. Double-click the **Eidith** icon. Wait for the light in the corner to say "online".
4. Say one test line to check the mic, then say **goodbye** so she's fresh.

## The demo

| # | Shows | You say | She should |
|---|---|---|---|
| 1 | Face recognition | Sit in front of the camera, press Space, **hi eidith** | Recognize you, or ask your name |
| 2 | Who she is | **who are you** | Introduce herself |
| 3 | How she's built | **did you use chatgpt** | Explain she's self-trained, on this laptop |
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
| 14 | Sleep | **good night** | Eyes close, z's float up |
| 15 | Wake up | Press any key | She wakes up |

Let the teacher try her after step 13. She handles odd messages well, and that's the most convincing part.

## If something goes wrong

- **Mic isn't hearing you:** type in her window. Everything works the same.
- **Camera fails:** carry on and tell her your name. Eye tracking and face recognition just switch off.
- **No sound:** check the Windows volume and output device. Her replies still show as chat bubbles.
- **Her window closes or freezes:** close it, double-click the icon again. She's back in about 6 seconds, and her memory is saved.
- **She gives a weird answer:** laugh, and say **no thats wrong**. Correcting her is part of the demo: she learns from it.

## Numbers for the teacher

Measured on November 21, 2026.

| What | Number |
|---|---|
| Her GPT | 20.4 million parameters, self-trained (8 layers, 8 heads, 384 size) |
| Intent understanding, fresh test | 120 of 133 new sentences right (90.2%) |
| Safety sentences caught | 16 of 16 |
| Conversation tests | 66 conversations, 644 checks, all passing |
| Crash test | 553 strange messages, 0 crashes |
| Hearing (Whisper small.en on the GPU) | 2.5% wrong words, 0.73 s a sentence, measured on her own voice |

Whisper (ears) and Kokoro (voice) are pretrained, downloaded models. Everything that **understands and decides** is self-trained.
