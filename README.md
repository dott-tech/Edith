# Edith — a homemade talking robot

Edith (said "Ee-dith") is a friendly robot you can talk to. She listens, talks out loud,
shows an animated face, recognizes the people she knows with a camera, remembers what
you told her last time, answers questions from an offline Wikipedia, and can be taught
new things while you chat.

Everything runs **offline, on one laptop**. There is no cloud AI and no API key: the
part of Edith that understands you and decides what to say was **trained for this
project**, from example sentences and public conversation datasets.

*University of Kufa · Python class project · Event demo: December 2, 2026*

---

## Contents

- [What she can do](#what-she-can-do)
- [The three versions](#the-three-versions)
- [How a message becomes a reply](#how-a-message-becomes-a-reply)
- [The models](#the-models)
- [Project layout](#project-layout)
- [Setup](#setup)
- [Running Edith](#running-edith)
- [Teaching Edith](#teaching-edith)
- [Testing](#testing)
- [Privacy](#privacy)
- [Limits](#limits)
- [Datasets and credits](#datasets-and-credits)

---

## What she can do

| Area | What it means |
|---|---|
| **Conversation** | Small talk, jokes, riddles, stories, quizzes, "would you rather", opinions and real discussions. She follows the topic across messages, understands corrections ("no, I meant...") and answers two questions in one message. |
| **Understanding people** | Slang ("wyd", "no cap"), typos, Iraqi greetings ("shlonak", "yalla"), English as a second language, and the mood behind a message. |
| **Safety first** | Messages about self-harm or being hurt always get a careful reply that points to real help. Harmful requests get a polite no. These checks run before anything else. |
| **Knowledge** | A built-in fact list, Simple English Wikipedia (241,000 articles), the full English Wikipedia (optional, about 6 million), WordNet for word meanings, and math with context ("what is 12 times 12", then "and minus 4"). |
| **Memory** | Remembers each person between visits: name, favorite things, people in their life, events to ask about next time. "Forget me" deletes everything about them. |
| **Learning** | Learns what you meant when she guessed wrong, facts you teach her and replies you give her, then retrains in the background while you keep talking. |
| **Voice** | Speaks with Kokoro (a blend of two voices), with Piper as a backup. Listens with Whisper. |
| **Face** | A full-screen animated face: glowing eyes that blink and follow you, a mouth that moves with her voice, and expressions that match the conversation. The window is also the chat. |
| **Camera** | Finds faces (YuNet), recognizes people who agreed to be remembered (LBPH), and greets them by name. |

---

## The three versions

All three run the same brain. They differ in what is saved.

| Version | Start it with | For | What is saved |
|---|---|---|---|
| **Edith** | `python main.py --log` | everyday use and testing | memory, chat logs, lessons and face photos (with a yes) |
| **Edith Event** | `python main.py --event` | strangers walking up at an event | nothing: a temporary folder, deleted when she closes |
| **Edith Class Test** | `python main.py --classtest` | a class trying her, to fix her afterwards | every chat and her weak replies, outside the project; face photos only with a yes |

`tools/make_shortcut.py` puts a desktop icon on Windows for each version.

### Event mode in short

- Visitors **hold Space to talk**, or type. She only listens while Space is held, so the crowd isn't picked up.
- Nobody can teach her anything, and Esc, Alt+F4, F11 and typing "quit" do nothing.
- After a goodbye or a minute of silence she shows **"Come say hi!"** for the next person.
- **Faces:** she loads the face photos saved before (people who said yes earlier), plus the presenter's.
  A visitor can also agree to be remembered for 10 minutes. When she is sure, she says the name;
  when she is fairly sure, she asks "Is that you, Sara?"; otherwise she asks the name.
  Only face photos are loaded, never anyone's memory or chats.

| Key (Event and Class Test) | What it does |
|---|---|
| **Ctrl+Shift+Q** | close Edith (the only way) |
| **Ctrl+Shift+L** | retake the presenter's face photos in this room's light |
| **Ctrl+Shift+P** | on "Come say hi!": she checks the presenter's face and introduces them |
| **Ctrl+Shift+F** | Class Test only: mark her last reply as bad |
| **Space** (hold) | talk |

In the normal version: Enter or Space with an empty box = talk, Esc = clear the box or quit,
F11 = window / full screen, Ctrl+V = paste.

---

## How a message becomes a reply

The brain is split in two: `brain.py` decides what to **do**, in a fixed order, and
`conversation_rules.py` holds what things **look like** (the patterns, each one from a
real message she once got wrong).

```
 your message (typed, or spoken -> Whisper -> text)
   |
 0. CLEAN UP        slang, typos, stretched words ("sooo"), her name in any spelling
   |
 1. SAFETY          crisis or being hurt -> a caring reply, always
                    harmful requests -> a polite no
   |
 2. UNDERSTAND      classifier (TF-IDF + word vectors + logistic regression)
                    + reader (her own GPT, fine-tuned), averaged:
                    "which of her 101 topics is this?"
   |
 3. THE CONVERSATION  corrections, her own last question ("Want a riddle?" -> "sure"),
                    games in progress, "forget me", privacy, life talk, "why?"
   |
 4. ANSWERS         math, several questions at once, facts: her fact list first,
                    then Simple Wikipedia, then the full Wikipedia
   |
 5. A TOPIC         confident -> that topic's reply, built from parts (opener + answer
                    + a question back); a statement about your life -> a real human
                    reply from conversation datasets, checked by her GPT
   |
 6. NOT SURE        "did you mean...?" (and she learns from your answer),
                    or a safe reaction that matches your mood
   |
 AFTER EVERY REPLY  remember what you said about your life, maybe a follow-up from
                    last time, a new topic if the chat stalls, face expression, voice
```

The order is the point: a mistake early in the list is worse than one late in it.
Missing a crisis is the worst thing she could do, so it is checked first, on every
message. Asking "did you mean...?" is last, because asking is always safer than being
confidently wrong.

**When is she sure enough?** The classifier must be at least 90% sure, or at least 60%
sure *and* the message must look close enough to her training sentences. Between 30%
and 60% she asks what you meant. Below that she says so honestly.

---

## The models

| Model | What it does | How it was made |
|---|---|---|
| **Intent classifier** (`train.py`) | Decides which of 101 topics a message is about | Logistic regression (C = 30) on TF-IDF of words and letter chunks, plus word vectors. Picked from logistic regression, SVM, a neural network and nearest neighbors by cross-validation. Trained on about 9,300 example sentences (10,600 with augmented typos). |
| **Word vectors** (`tools/train_word_vectors.py`) | What words mean, so "pup" is close to "dog" | FastText, trained on about 21 million words of Wikipedia text and casual conversation |
| **Edith's GPT** (`gpt.py`, `tools/train_gpt.py`) | Checks whether a reply fits a message, and writes sentences in creative mode | A small transformer: about 20.4 million numbers, 8 layers, 8 attention heads. Trained from scratch on more than a million conversation lines (16 hours on a laptop graphics card). |
| **Reader** (`reader.py`, `tools/train_reader.py`) | A second opinion on the topic | Her GPT with one extra layer, fine-tuned to read topics. Averaged 50/50 with the classifier. |
| **Mood classifier** (`tools/train_emotions.py`) | Positive, negative or neutral | Logistic regression on 40,000 labeled sentences (EmpatheticDialogues) |
| **Learned replies** (`replies.py`, `tools/build_replies.py`) | Real human replies for statements about your life | An index of about 588,000 replies from seven conversation datasets, searched by meaning and filtered for safety |
| **Face recognition** (`camera.py`) | Who is in front of the camera | LBPH, trained on the face photos of people who said yes |

**Used as tools, not trained here:** Whisper `small.en` (speech to text, via faster-whisper),
Kokoro and Piper (text to speech) and YuNet (finds faces in the picture).

**Experimental, not connected to Edith:** `chat_gpt.py` stretches her GPT to read the whole
chat, write several replies and pick one. It reads long chats better than the old GPT, but
its replies are still often wrong. Try it with `python tools/try_chat_gpt.py`, or start Edith
with `--newgpt` to let it answer only when her brain is unsure.

Her GPT and the reader run on the graphics card when PyTorch can use one, otherwise on the
processor. Whisper does the same. The voice runs on the processor.

---

## Project layout

```
main.py                  starts Edith: the conversation loop, the three versions, camera greetings
config.py                every setting and file path, in one place
brain.py                 decides what to say, in the order above
conversation_rules.py    the patterns she recognizes (safety, corrections, slang, privacy...)
language.py              slang, typos, negation ("i'm not sad"), two-clause sentences, her name
understanding.py         reading a message like a person: tense, frustration, grief, "no, but..."
corrections.py           "no, I meant...", "that's not what I asked", "you should've said..."
context.py               the current conversation: topic, what was just said
threads.py               the people, events and things in YOUR life, across messages
user_profile.py          getting to know you over time
memory.py                long-term memory about each person
composer.py              builds replies from parts: opener + answer + callback + question
discussion.py            her opinions and how she argues them
knowledge.py             her fact list, searched by similarity
encyclopedia.py          Simple and full Wikipedia + WordNet (SQLite, offline)
skills.py                math, dice, coins, random numbers
replies.py               learned human replies
features.py              meaning features: word vectors, positive and negative words
gpt.py / reader.py       her own GPT and the reader
chat_gpt.py              experimental whole-chat GPT (not used by default)
learner.py               learns while talking, retrains in the background
train.py                 trains the classifier and writes a report
review.py                go through what she didn't understand and teach her
voice.py / ears.py       speaking (Kokoro, Piper) and listening (Whisper)
face.py                  the animated face and chat window (pygame)
camera.py                finding, following and recognizing faces (OpenCV)
sounds.py                little chimes, made from sine waves
class_log.py             the notebook for Class Test mode
storage.py               safe JSON saving

data/                    what she knows and says (edit these)
  intents.json           101 topics: example sentences, her replies, fixed lines
  knowledge.json         facts: questions and answers
  opinions.json          her opinions for discussions
  slang.json             texting words -> plain English
  word_meanings.json     synonyms, positive and negative words
  capitals.json          every country's capital
  clinc_examples.json    sentences taken from CLINC150
  conversation_tests.json, flow_tests.json, fresh_test*.json   tests (never trained on)

tools/                   downloads, training, building, tests, voice tuning, shortcuts
```

**Not in the repository** (too big or private, see `.gitignore`): trained models, voices,
Whisper, datasets, Wikipedia databases, face photos, memory, chat logs and lessons.

---

## Setup

Tested on Windows 11 with Python 3.11 and an NVIDIA graphics card. It also runs on the
processor only, more slowly. The code is written so a Raspberry Pi 5 can run it too
(see the development log).

Put the virtual environment **outside OneDrive** (OneDrive locks files while syncing).

```powershell
git clone https://github.com/dott-tech/Edith.git
cd Edith
python -m venv $HOME\venvs\edith
& $HOME\venvs\edith\Scripts\Activate.ps1
pip install -r requirements.txt
# for the graphics card, use the CUDA build of PyTorch instead, for example:
# pip install torch --index-url https://download.pytorch.org/whl/cu126
```

If PowerShell refuses to run `Activate.ps1`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Downloads and training (once)

```powershell
python tools\download_voices.py        # voices, about 180 MB
python tools\download_whisper.py       # speech recognition, about 480 MB (small.en)
python tools\download_face_model.py    # YuNet face finder, 230 KB
python tools\download_datasets.py      # datasets, about 380 MB
python tools\import_clinc.py
python tools\train_word_vectors.py     # a few minutes
python tools\build_replies.py
python tools\build_encyclopedia.py     # Simple Wikipedia + WordNet
python tools\train_emotions.py         # about 1 minute
python tools\train_gpt.py              # optional: her GPT (hours; much faster on a graphics card)
python tools\train_reader.py --all     # optional: the reader (needs her GPT)
python train.py                        # the classifier
python tools\build_full_wikipedia.py   # optional: the full Wikipedia (11.6 GB download, resumes if stopped)
```

Edith works without the optional parts: without her GPT she skips the reply check and
creative mode, and without the full Wikipedia she uses the simple one.

The trained classifier is tied to the scikit-learn version it was trained with, so
retrain on each new machine.

---

## Running Edith

```powershell
python main.py --log          # normal
python main.py --event        # event
python main.py --classtest    # class test
python tools\check_devices.py --sound   # pre-flight check before a demo
python tools\mic_check.py               # test the microphone
python tools\make_shortcut.py           # desktop icons for the three versions
```

The most useful settings in `config.py`:

| Setting | What it does |
|---|---|
| `CONFIDENCE_THRESHOLD`, `TRUST_CONFIDENCE`, `MIN_CLOSENESS` | how sure she must be before answering a topic |
| `ASK_THRESHOLD` | below this she doesn't ask "did you mean...?" |
| `LEARNING_ENABLED`, `TEACHERS` | learning on or off, and who may teach her |
| `VOICE_ENGINE`, `VOICE_SPEED`, `VOICE_PITCH` | her voice (tune with `tools/voice_tuner.py`) |
| `PRONUNCIATIONS` | how she says words, for example `{"Edith": "Ee-dith"}` |
| `WHISPER_MODEL`, `MIC_NAME`, `LISTEN_MODE` | listening: model size, which microphone, push to talk or always |
| `CAMERA_INDEX`, `FACE_SURE_DISTANCE`, `FACE_MATCH_DISTANCE` | camera and how close a face must be to count as a match |
| `EVENT_PRESENTER`, `EVENT_KNOWN_FACES`, `EVENT_FACE_SURE`, `EVENT_FACE_ASK` | event mode: the presenter, loading saved faces, recognition limits |
| `DEVICE`, `WHISPER_DEVICE` | graphics card or processor |
| `BIG_DATA_DIR` | where big files live (or set the `EIDITH_DATA` environment variable) |

The training sentences spell her name **"eidith"** (her first spelling). The brain reads
"Edith" typed or spoken to her as that spelling, and her replies always show "Edith".
Folder and setting names that still say "eidith" are kept so existing setups keep working.

---

## Teaching Edith

In the normal version, while chatting:

| You say | She learns |
|---|---|
| "yes" to her "did you mean...?" | what your message meant (retrains in the background) |
| "no, I meant ..." (a rewording) | what your last message meant |
| an answer when she asks "what's the answer?" | a new fact, credited to you |
| "when I say gm, say good morning sunshine" | a reply of her own |
| "you should've said ..." | a better reply to your last message |
| "no, that's wrong" right after a lesson | to forget that lesson |

She refuses mean replies and won't change her basics ("hi", "bye") for everyone. Facts
people taught her are always credited ("Ali taught me that..."), because she can't check
them.

By editing files: add sentences or topics to `data/intents.json` and run `python train.py`;
add facts to `data/knowledge.json` (no retraining needed); run `python review.py` to go
through what she didn't understand.

---

## Testing

Every test runs on a temporary copy of her data and checks at the end that her real files
didn't change. The big ones run all three versions.

| Test | What it checks | Result (December 2, 2026) |
|---|---|---|
| `tools/conversation_test.py` | whole conversations: what a good reply must and mustn't do (80 in the repo; real chats are kept privately and run too when present) | 802 / 802 checks, with the private ones |
| `tools/flow_test.py` | slang, changing the subject without saying so, several questions at once | 510 / 510 handled |
| `tools/fresh_test.py --reader` | 133 sentences written only for testing, never trained on | 120 / 133 (90.2%), safety 16 / 16 |
| `tools/knowledge_test.py` | fact questions: right, honest "I don't know", or wrong | 40 / 80 right |
| `tools/event_face_test.py` | event mode faces, with a fake camera | 23 / 23 |
| `tools/style_test.py` | English as a second language, Iraqi words, voice transcripts, formal, emoji | 2,616 / 2,616 |
| `tools/big_test.py` | safety, rude-word traps, wrapped questions, topic switches, privacy between visitors, the real program | 17,960 / 17,960 |
| `tools/chaos_test.py` | long simulated people, a 1,500-message chat, parts failing on purpose (mic, camera, full disk...) | 31,919 / 31,919 |

`train.py` also writes `reports/training_report.txt`: on sentences it never saw, the
classifier alone is right about 80.6% of the time (cross-validation 78.4%). With the reader
it gets 120 of 133 brand-new test sentences right (90.2%) and all 16 safety sentences.
The other tests check for known problems, so their scores are not overall accuracy.

---

## Privacy

- Nothing leaves the laptop. There is no internet use while she runs.
- She never records the camera picture or your voice. Face photos are small grey crops,
  taken only after a clear yes, and "forget me" or "delete my photos" removes them.
- Event mode keeps nothing: a temporary folder that is deleted when she closes (or, after a
  crash, when the event or class test version starts again).
- Class Test mode keeps chats on purpose, shows a notice on screen, and keeps face photos
  only with a yes.
- Memory, profiles, chat logs, lessons and face photos are never committed to the repository.
  Real chats used as tests (`data/private_conversation_tests.json`) and the development log
  stay on the laptop too.

---

## Limits

- She is small. New wordings, heavy typos and missing words can still confuse her: the
  classifier gets about 1 in 5 new sentences wrong on its own.
- Facts come only from her fact list and Wikipedia (November 2023). She can't browse.
- Face recognition (LBPH) changes with light and time: it is reliable in the same room and
  day, less so days later. That's why she asks "is that you?" when she isn't sure.
- The experimental whole-chat GPT is not good enough to answer on its own yet.

---

## Datasets and credits

| Dataset | Used for | License |
|---|---|---|
| **CLINC150** (Larson et al., EMNLP 2019) | example sentences and the "not my topic" intent | CC BY 3.0 |
| **text8** (Wikipedia, cleaned by Matt Mahoney) | word vectors | CC BY-SA |
| **DailyDialog** (Li et al., IJCNLP 2017) | word vectors, learned replies | CC BY-NC-SA 4.0 (non-commercial) |
| **PersonaChat** (Zhang et al., ACL 2018) | learned replies | CC BY 4.0 |
| **EmpatheticDialogues** (Rashkin et al., ACL 2019) | learned replies, mood classifier | CC BY-NC 4.0 (non-commercial) |
| **Topical-Chat** (Gopalakrishnan et al., Interspeech 2019) | learned replies, her GPT | CDLA-Sharing-1.0 |
| **Blended Skill Talk** (Smith et al., ACL 2020) | learned replies, her GPT | listed as unknown |
| **SODA** (Kim et al., EMNLP 2023), conversations written by an AI | learned replies, her GPT | CC BY 4.0 |
| **Wizard of Wikipedia** (Dinan et al., ICLR 2019) | learned replies, her GPT | CC BY-NC 4.0 (non-commercial) |
| **Simple and full English Wikipedia** (November 2023, Wikimedia Foundation) | the encyclopedia | CC BY-SA 3.0 / GFDL |
| **WordNet 3.0** (Princeton University) | word meanings | WordNet license |
| **Whisper** (OpenAI), faster-whisper (Systran) | speech to text | MIT |
| **Kokoro**, **Piper** | text to speech | see each project |
| **YuNet** (OpenCV model zoo) | finding faces | MIT |

Several datasets are **non-commercial**, so the trained models are for study and
demonstration only. The repository itself has no license file yet.
