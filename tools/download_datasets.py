"""
download_datasets.py - download the outside datasets Eidith learns from (one time).

    python tools/download_datasets.py

Files go to data/external/ (about 380 MB; not stored in git).
The PersonaChat archive is 223 MB, but only 2 of its 21 files are kept and
the archive is deleted afterwards.
Then run:
    python tools/import_clinc.py          (CLINC150 -> data/clinc_examples.json)
    python tools/train_word_vectors.py    (word meanings, ~4 minutes)
    python tools/build_replies.py         (learned human replies, ~40 seconds)
    python tools/train_emotions.py        (mood classifier, ~1 minute)
    python tools/build_encyclopedia.py    (Wikipedia + WordNet search database, ~2 minutes)
    python train.py

Datasets (please credit them, e.g. in your presentation):
- CLINC150: Larson et al., "An Evaluation Dataset for Intent Classification
  and Out-of-Scope Prediction", EMNLP 2019. CC BY 3.0.
- text8: first 100 MB of English Wikipedia (2006), cleaned by Matt Mahoney.
  Wikipedia text is CC BY-SA. Mirror hosted by the gensim project.
- DailyDialog: Li et al., "DailyDialog: A Manually Labelled Multi-turn
  Dialogue Dataset", IJCNLP 2017. CC BY-NC-SA 4.0 (non-commercial).
  Copy hosted by the ConvLab project on Hugging Face.
- PersonaChat: Zhang et al., "Personalizing Dialogue Agents: I have a dog,
  do you have pets too?", ACL 2018. CC BY 4.0. Hosted by ParlAI (Meta).
- EmpatheticDialogues: Rashkin et al., "Towards Empathetic Open-domain
  Conversation Models", ACL 2019. CC BY-NC 4.0. Hosted by ParlAI (Meta).
- Simple English Wikipedia (1 November 2023 dump), CC BY-SA 3.0 / GFDL.
  Cleaned plain-text version by the Wikimedia Foundation on Hugging Face.
- WordNet 3.0, Princeton University (WordNet license: free to use with credit).
  Copy hosted by the NLTK project.
"""
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FILES = {
    "clinc150/data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "clinc150/LICENSE": "https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE",
    "text8/text8.gz": "https://github.com/RaRe-Technologies/gensim-data/releases/download/text8/text8.gz",
    "dailydialog/data.zip": "https://huggingface.co/datasets/ConvLab/dailydialog/resolve/main/data.zip",
    "simplewiki/simplewiki-20231101.parquet":
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet",
    "wordnet/wordnet.zip": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
}
# Archives: (folder, url, files to keep from inside it)
ARCHIVES = [
    ("personachat", "https://dl.fbaipublicfiles.com/parlai/personachat/personachat.tgz",
     ["personachat/train_none_original.txt", "personachat/valid_none_original.txt"]),
    ("empatheticdialogues", "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz",
     ["empatheticdialogues/train.csv", "empatheticdialogues/valid.csv", "empatheticdialogues/test.csv"]),
]


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, temp)   # temp name first, so a broken download never looks finished
    temp.replace(path)
    print(f"   done ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    for name, url in FILES.items():
        path = config.EXTERNAL_DIR / name
        if path.exists():
            print(f"already have {name}")
            continue
        print(f"downloading {name} ...")
        download(url, path)

    for folder, url, keep in ARCHIVES:
        if all((config.EXTERNAL_DIR / name).exists() for name in keep):
            print(f"already have {folder}")
            continue
        archive = config.EXTERNAL_DIR / folder / Path(url).name
        print(f"downloading {folder} ...")
        download(url, archive)
        with tarfile.open(archive) as tar:
            # filter="data" refuses files that try to escape the folder (safe extraction)
            tar.extractall(config.EXTERNAL_DIR, members=[tar.getmember(n) for n in keep], filter="data")
        archive.unlink()                      # only the files we need are kept
        print(f"   kept {len(keep)} files, deleted the archive")
    print("All datasets ready.")


if __name__ == "__main__":
    main()
