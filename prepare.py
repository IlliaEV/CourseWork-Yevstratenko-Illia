"""Крок 1. Завантажує дані та моделі, формує тестову вибірку (200 записів, seed=42)."""
import csv, hashlib, random, shutil, sys, tarfile, urllib.request, zipfile
from common import DATA, MODELS, N_TEST, SEED, VOSK_DIR, read_csv

GH = "https://github.com/"
DATASET = GH + "egorsmkv/cv10-uk-testset-clean/releases/download/v1.1/filtered-cv10-test.zip"
LABELS = "https://raw.githubusercontent.com/egorsmkv/cv10-uk-testset-clean/main/labels_relative.csv"
VOSK = GH + "slaviboy/VideoSubtitles-speech-models/releases/download/vosk-uk-v1/vosk-model-small-uk-v3-small.zip"
VOSK_SHA256 = "ee05b6a8c796c53c61cd1c821d38e897e5bd67b4d691d8797ec8f9e5100d4247"
WHISPER = GH + "k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-{}.tar.bz2"


def download(url, path):
    if path.exists():
        return
    print("Завантаження", url)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(path)


def main():
    DATA.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    download(DATASET, DATA / "cv10.zip")
    if not (DATA / "filtered-cv10-test").exists():
        zipfile.ZipFile(DATA / "cv10.zip").extractall(DATA)
    download(LABELS, DATA / "labels.csv")

    download(VOSK, MODELS / "vosk-uk.zip")
    with open(MODELS / "vosk-uk.zip", "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != VOSK_SHA256:
            sys.exit("Контрольна сума моделі Vosk не збігається. Видаліть файл і повторіть.")
    if not VOSK_DIR.exists():
        zipfile.ZipFile(MODELS / "vosk-uk.zip").extractall(MODELS)

    sizes = ["base"] if "--no-turbo" in sys.argv else ["base", "turbo"]
    for size in sizes:
        archive = MODELS / f"whisper-{size}.tar.bz2"
        if not (MODELS / f"sherpa-onnx-whisper-{size}").exists():
            download(WHISPER.format(size), archive)
            with tarfile.open(archive) as t:
                t.extractall(MODELS, filter="data")
            archive.unlink()

    rows = read_csv(DATA / "labels.csv")
    sample = random.Random(SEED).sample(rows, N_TEST)
    with open(DATA / "sample.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "text"])
        w.writeheader()
        w.writerows(sample)
    print(f"Готово: {N_TEST} тестових записів із {len(rows)}.")


if __name__ == "__main__":
    main()
