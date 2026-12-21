"""Download GlobalWeatherRepository.csv from Kaggle into data/.

The dataset is public, so no Kaggle API key is needed for this endpoint.
Usage: python scripts/download_data.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import KAGGLE_DATASET, RAW_CSV  # noqa: E402

URL = (f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}/"
       "GlobalWeatherRepository.csv")


def main() -> None:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}\n -> {RAW_CSV}")
    urllib.request.urlretrieve(URL, RAW_CSV)
    print(f"Done ({RAW_CSV.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
