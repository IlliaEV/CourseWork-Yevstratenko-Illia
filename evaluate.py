"""Крок 5. Метрики, базова лінія, стабільність і графіки -> results/summary.json."""
import json, random, sys, wave
from collections import Counter
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import DATA, RESULTS, SEED, load_sample, normalize, read_csv

ENGINES = {"vosk": "Vosk small-uk", "whisper_base": "Whisper base (локально)",
           "whisper_turbo": "Whisper turbo (локально)", "whisper_cloud": "Whisper (хмара)"}


def baseline_predictions(sample):
    """Тривіальна базова лінія: найчастіші слова корпусу, кількість — за тривалістю аудіо.
    Статистика рахується лише на записах, що НЕ входять до тестової вибірки."""
    test = {r["path"] for r in sample}
    words, seconds = Counter(), 0.0
    for r in read_csv(DATA / "labels.csv"):
        if r["path"] not in test:
            words.update(normalize(r["text"]).split())
            with wave.open(str(DATA / r["path"])) as w:
                seconds += w.getnframes() / w.getframerate()
    rate = sum(words.values()) / seconds
    ranked = [w for w, _ in words.most_common(100)]
    preds = {}
    for r in sample:
        with wave.open(str(DATA / r["path"])) as w:
            dur = w.getnframes() / w.getframerate()
        preds[r["path"]] = " ".join(ranked[: max(1, round(rate * dur))])
    return preds, rate


def cut_loop(text):
    """Зациклення декодера: фраза повторюється. Лишаємо текст до першого повтору початку."""
    w = text.split()
    for p in range(3, len(w) - 2):
        if w[p:p + 3] == w[:3]:
            return " ".join(w[:p]), True
    return text, False


def score(ref, hyp):
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    return dict(S=w.substitutions, D=w.deletions, I=w.insertions, H=w.hits,
                N=w.substitutions + w.deletions + w.hits,
                ce=c.substitutions + c.deletions + c.insertions,
                cn=c.substitutions + c.deletions + c.hits)


def rate(items, num=("S", "D", "I"), den="N"):
    return 100 * sum(sum(x[k] for k in num) for x in items) / sum(x[den] for x in items)


def bootstrap(a, b=None, n=2000):
    """95 % довірчий інтервал WER (або парної різниці WER a - b)."""
    rng = random.Random(SEED)
    idx, vals = range(len(a)), []
    for _ in range(n):
        s = rng.choices(idx, k=len(a))
        v = rate([a[i] for i in s])
        if b is not None:
            v -= rate([b[i] for i in s])
        vals.append(v)
    return [round(float(np.percentile(vals, q)), 2) for q in (2.5, 97.5)]


def reference(refs, common):
    """Довідкові виміри на іншому процесорі (results_reference/), якщо вони є."""
    ref_dir = RESULTS.parent / "results_reference"
    res = {}
    for key in ("whisper_base", "whisper_turbo"):
        path = ref_dir / f"{key}.csv"
        if not path.exists():
            continue
        rows = {r["file"]: r for r in read_csv(path)}
        if not all(r["path"] in rows for r in common):
            continue
        sc = [score(ref, normalize(rows[r["path"]]["hypothesis"])) for ref, r in zip(refs, common)]
        lat = np.array([float(rows[r["path"]]["latency"]) for r in common])
        meta = json.loads((ref_dir / f"{key}.meta.json").read_text(encoding="utf-8"))
        res[key] = dict(wer=round(rate(sc), 2), cer=round(100 * sum(x["ce"] for x in sc) /
                        sum(x["cn"] for x in sc), 2), lat_med=round(float(np.median(lat)), 3),
                        loops=sum(cut_loop(normalize(rows[r["path"]]["hypothesis"]))[1] for r in common),
                        cpu=meta["cpu"])
    return res


def main():
    sample = load_sample()
    data = {}
    for key in ENGINES:
        path = RESULTS / f"{key}.csv"
        if path.exists():
            data[key] = {r["file"]: r for r in read_csv(path)}
    if "vosk" not in data:
        sys.exit("Немає results/vosk.csv — спочатку запустіть run_vosk.py")
    # однакова вибірка для всіх: лише записи, оброблені кожною системою
    common = [r for r in sample if all(r["path"] in d for d in data.values())]
    refs = [normalize(r["text"]) for r in common]
    if len(common) < len(sample):
        print(f"УВАГА: порівняння лише на {len(common)} із {len(sample)} записів. "
              "Для фінальної роботи доробіть усі заміри.")
    base_preds, words_per_sec = baseline_predictions(sample)

    scores = {"baseline": [score(ref, base_preds[r["path"]]) for ref, r in zip(refs, common)]}
    for key, rows in data.items():
        scores[key] = [score(ref, normalize(rows[r["path"]]["hypothesis"]))
                       for ref, r in zip(refs, common)]

    cleaned = {k: [cut_loop(normalize(rows[r["path"]]["hypothesis"])) for r in common]
               for k, rows in data.items()}
    scores_clean = {k: [score(ref, h) for ref, (h, _) in zip(refs, v)] for k, v in cleaned.items()}
    durations = [float(data["vosk"][r["path"]]["duration"]) for r in common]
    out = dict(n=len(common), audio_minutes=round(sum(durations) / 60, 1),
               ref_words=sum(x["N"] for x in scores["vosk"]),
               mean_duration=round(float(np.mean(durations)), 2),
               words_per_sec=round(words_per_sec, 2), engines={}, diff={}, order=[])

    for key, sc in scores.items():
        e = dict(name=ENGINES.get(key, "Базова лінія"), wer=round(rate(sc), 2),
                 cer=round(100 * sum(x["ce"] for x in sc) / sum(x["cn"] for x in sc), 2),
                 S=sum(x["S"] for x in sc), D=sum(x["D"] for x in sc), I=sum(x["I"] for x in sc),
                 exact=round(100 * np.mean([x["S"] + x["D"] + x["I"] == 0 for x in sc]), 1),
                 ci=bootstrap(sc),
                 folds=[round(rate(sc[i::5]), 2) for i in range(5)])
        if key in data:
            e.update(loops=sum(f for _, f in cleaned[key]), wer_clean=round(rate(scores_clean[key]), 2),
                     cer_clean=round(100 * sum(x["ce"] for x in scores_clean[key]) /
                                     sum(x["cn"] for x in scores_clean[key]), 2))
            rows = [data[key][r["path"]] for r in common]
            lat = np.array([float(x["latency"]) for x in rows])
            e.update(lat_mean=round(float(lat.mean()), 3), lat_med=round(float(np.median(lat)), 3),
                     lat_p95=round(float(np.percentile(lat, 95)), 3),
                     rtf=round(sum(float(x["proc_time"]) for x in rows) / sum(durations), 3),
                     meta=json.loads((RESULTS / f"{key}.meta.json").read_text(encoding="utf-8")),
                     digits=sum(any(c.isdigit() for c in x["hypothesis"]) for x in rows))
        out["engines"][key] = e
        out["order"].append(key)

    for key in data:
        if key != "vosk":
            out["diff"][key] = dict(
                delta=round(out["engines"]["vosk"]["wer"] - out["engines"][key]["wer"], 2),
                ci=bootstrap(scores["vosk"], scores[key]),
                vosk_better=sum(a["S"] + a["D"] + a["I"] < b["S"] + b["D"] + b["I"]
                                for a, b in zip(scores["vosk"], scores[key])),
                other_better=sum(a["S"] + a["D"] + a["I"] > b["S"] + b["D"] + b["I"]
                                 for a, b in zip(scores["vosk"], scores[key])))

    out["diff_clean"] = {k: dict(delta=round(out["engines"]["vosk"]["wer_clean"] - out["engines"][k]["wer_clean"], 2),
                                 ci=bootstrap(scores_clean["vosk"], scores_clean[k])) for k in data if k != "vosk"}
    out["reference"] = reference(refs, common)
    # найгірші випадки Vosk
    worst = sorted(zip(common, scores["vosk"]),
                   key=lambda t: -(t[1]["S"] + t[1]["D"] + t[1]["I"]) / t[1]["N"])[:5]
    best_w = "whisper_cloud" if "whisper_cloud" in data else (
        "whisper_turbo" if "whisper_turbo" in data else None)
    out["worst"] = [dict(file=r["path"].split("/")[-1], ref=normalize(r["text"]),
                         vosk=normalize(data["vosk"][r["path"]]["hypothesis"]),
                         whisper=normalize(data[best_w][r["path"]]["hypothesis"]) if best_w else "")
                    for r, _ in worst]
    subs = Counter()
    for ref, r in zip(refs, common):
        hyp = normalize(data["vosk"][r["path"]]["hypothesis"])
        res = jiwer.process_words(ref, hyp)
        for ch in res.alignments[0]:
            if ch.type == "substitute":
                for a, b in zip(ref.split()[ch.ref_start_idx:ch.ref_end_idx],
                                hyp.split()[ch.hyp_start_idx:ch.hyp_end_idx]):
                    subs[(a, b)] += 1
    out["top_subs"] = [[a, b, n] for (a, b), n in subs.most_common(8)]
    (RESULTS / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    plots(out, data, common)
    print(f"Записів: {out['n']}, слів в еталоні: {out['ref_words']}")
    for k in out["order"]:
        e = out["engines"][k]
        print(f"{e['name']:28} WER {e['wer']:6.2f} %  CER {e['cer']:6.2f} %  "
              f"затримка (медіана) {e.get('lat_med', float('nan')):.3f} с")


def plots(out, data, common):
    plt.rcParams.update({"font.size": 12})
    keys = [k for k in out["order"] if k != "baseline"]
    names = [out["engines"][k]["name"].replace(" (", "\n(") for k in out["order"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names))
    for off, m in ((-0.2, "wer"), (0.2, "cer")):
        bars = ax.bar(x + off, [out["engines"][k][m] for k in out["order"]], 0.4, label=m.upper())
        ax.bar_label(bars, fmt="%.1f", fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylabel("Помилки, %")
    ax.margins(y=0.12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_wer.png", dpi=180)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in keys:
        rows = [data[k][r["path"]] for r in common]
        ax.scatter([float(r["duration"]) for r in rows], [float(r["latency"]) for r in rows],
                   s=12, label=out["engines"][k]["name"])
    ax.set_xlabel("Тривалість запису, с")
    ax.set_ylabel("Затримка після кінця фрази, с")
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_latency.png", dpi=180)
    plt.close("all")


if __name__ == "__main__":
    main()
