"""Download Kaggle Playground S6E12 (Predicting Employee Attrition)."""
import zipfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
COMPETITION = "playground-series-s6e12"


def download():
    load_dotenv(ROOT / ".env")  # KAGGLE_API_TOKEN, or KAGGLE_USERNAME + KAGGLE_KEY
    from kaggle.api.kaggle_api_extended import KaggleApi

    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / "train.csv").exists():
        print("data/raw already has train.csv, skipping download")
        return
    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(COMPETITION, path=str(RAW), quiet=False)
    archive = RAW / f"{COMPETITION}.zip"
    with zipfile.ZipFile(archive) as z:
        z.extractall(RAW)
    archive.unlink()


if __name__ == "__main__":
    download()
    for f in sorted(RAW.iterdir()):
        print(f.name, f.stat().st_size)
