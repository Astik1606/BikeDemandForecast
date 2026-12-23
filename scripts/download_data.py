from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
OUTPUT_PATH = Path("data/raw/hour.csv")


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL}")
    with urlopen(DATA_URL, timeout=60) as response:
        archive = ZipFile(BytesIO(response.read()))
        with archive.open("hour.csv") as source:
            OUTPUT_PATH.write_bytes(source.read())
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
