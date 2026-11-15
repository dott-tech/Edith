"""
download_datasets.py - download the outside datasets Eidith learns from (one time).

    python tools/download_datasets.py

Files go to data/external/ (about 40 MB; not stored in git).
Then run:
    python tools/import_clinc.py          (CLINC150 -> data/clinc_examples.json)
    python tools/train_word_vectors.py    (word meanings, several minutes)
    python train.py

Datasets (please credit them, e.g. in your presentation):
- CLINC150: Larson et al., "An Evaluation Dataset for Intent Classification
  and Out-of-Scope Prediction", EMNLP 2019. CC BY 3.0.
- text8: first 100 MB of English Wikipedia (2006), cleaned by Matt Mahoney.
  Wikipedia text is CC BY-SA. Mirror hosted by the gensim project.
- DailyDialog: Li et al., "DailyDialog: A Manually Labelled Multi-turn
  Dialogue Dataset", IJCNLP 2017. CC BY-NC-SA 4.0 (non-commercial).
  Copy hosted by the ConvLab project on Hugging Face.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FILES = {
    "clinc150/data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "clinc150/LICENSE": "https://raw.githubusercontent.com/clinc/oos-eval/master/LICENSE",
    "text8/text8.gz": "https://github.com/RaRe-Technologies/gensim-data/releases/download/text8/text8.gz",
    "dailydialog/data.zip": "https://huggingface.co/datasets/ConvLab/dailydialog/resolve/main/data.zip",
}


def main():
    for name, url in FILES.items():
        path = config.EXTERNAL_DIR / name
        if path.exists():
            print(f"already have {name}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        temp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, temp)   # temp name first, so a broken download never looks finished
        temp.replace(path)
        print(f"   done ({path.stat().st_size / 1e6:.1f} MB)")
    print("All datasets ready.")


if __name__ == "__main__":
    main()
