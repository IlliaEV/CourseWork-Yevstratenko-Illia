"""Спільні функції експерименту: шляхи, нормалізація тексту, цикл вимірювання."""
import argparse, csv, json, platform, re, sys, time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
SAMPLE_RATE, N_TEST, SEED = 16000, 200, 42
VOSK_DIR = MODELS / "vosk-model-small-uk-v3-small"
FIELDS = ["file", "duration", "proc_time", "latency", "hypothesis"]


def normalize(text: str) -> str:
    """Однакова нормалізація для еталона та всіх гіпотез перед обчисленням WER/CER."""
    text = text.lower()
    for a in "’ʼ`´":
        text = text.replace(a, "'")
    text = re.sub(r"[^\w']+", " ", text)
    return " ".join(w.strip("'") for w in text.split() if w.strip("'"))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_sample():
    path = DATA / "sample.csv"
    if not path.exists():
        sys.exit("Немає data/sample.csv. Спочатку запустіть: python prepare.py")
    return read_csv(path)


def read_wav(rel_path):
    import soundfile as sf
    audio, sr = sf.read(DATA / rel_path, dtype="int16")
    assert sr == SAMPLE_RATE and audio.ndim == 1, "Очікується WAV 16 кГц, моно"
    return audio


def peak_rss_mb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def cpu_name():
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--max-seconds", type=float, default=0,
                   help="зупинитися після N секунд (повторний запуск продовжить)")
    p.add_argument("--limit", type=int, default=0, help="лише перші N записів")
    return p


def pending(name, args):
    """Записи, які ще не оброблені. Якщо таких немає, модель можна не завантажувати."""
    out = RESULTS / f"{name}.csv"
    done = {r["file"] for r in read_csv(out)} if out.exists() else set()
    rows = load_sample()
    if args.limit:
        rows = rows[: args.limit]
    todo = [r for r in rows if r["path"] not in done]
    if not todo:
        print(f"{name}: уже оброблено ({len(done)} записів), пропускаю. "
              "Щоб виміряти наново, видаліть файли results/" + name + ".*")
    return todo, done, rows


def run_engine(name, transcribe, args, meta, warmup=True):
    """Проганяє тестову вибірку. transcribe(audio) -> (текст, час обробки, затримка)."""
    import os
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{name}.csv"
    todo, done, rows = pending(name, args)
    if not todo:
        return
    start = time.time()
    if warmup:
        transcribe(read_wav(todo[0]["path"]))  # прогрів, у результати не входить
    with open(out, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for i, row in enumerate(todo, 1):
            if args.max_seconds and time.time() - start > args.max_seconds:
                break
            audio = read_wav(row["path"])
            text, proc, latency = transcribe(audio)
            writer.writerow(dict(file=row["path"], duration=round(len(audio) / SAMPLE_RATE, 3),
                                 proc_time=round(proc, 4), latency=round(latency, 4),
                                 hypothesis=text))
            f.flush()
            if i % 10 == 0:
                print(f"{name}: {len(done) + i}/{len(rows)}", flush=True)
    meta_path = RESULTS / f"{name}.meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta = dict(meta, date=date.today().isoformat(), cpu=cpu_name(), cores=os.cpu_count(),
                os=platform.system(), python=platform.python_version(),
                peak_rss_mb=round(max(peak_rss_mb(), old.get("peak_rss_mb", 0)), 1))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: оброблено {len(read_csv(out))}/{len(rows)} записів")
