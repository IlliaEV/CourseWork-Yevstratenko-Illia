"""Крок 2. Vosk (офлайн). Аудіо подається порціями по 0,25 с, як із мікрофона."""
import json, time
from vosk import KaldiRecognizer, Model, SetLogLevel
from common import pending, SAMPLE_RATE, VOSK_DIR, base_parser, run_engine

CHUNK = 4000  # 0,25 с


def make_transcriber(model):
    def transcribe(audio):
        rec = KaldiRecognizer(model, SAMPLE_RATE)
        parts, clock, total, n = [], 0.0, 0.0, len(audio)
        for i in range(0, n, CHUNK):
            data = audio[i:i + CHUNK].tobytes()
            arrival = min(i + CHUNK, n) / SAMPLE_RATE  # коли порція «прозвучала»
            t = time.perf_counter()
            if rec.AcceptWaveform(data):
                parts.append(json.loads(rec.Result())["text"])
            if i + CHUNK >= n:
                parts.append(json.loads(rec.FinalResult())["text"])
            dt = time.perf_counter() - t
            clock = max(clock, arrival) + dt  # модель потоку в реальному часі
            total += dt
        return " ".join(p for p in parts if p), total, clock - n / SAMPLE_RATE
    return transcribe


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    if not pending("vosk", args)[0]:
        raise SystemExit
    SetLogLevel(-1)
    t = time.perf_counter()
    model = Model(str(VOSK_DIR))
    load = time.perf_counter() - t
    size = sum(p.stat().st_size for p in VOSK_DIR.rglob("*") if p.is_file()) / 2**20
    run_engine("vosk", make_transcriber(model), args,
               dict(model=VOSK_DIR.name, load_time=round(load, 2), size_mb=round(size), threads=1))
