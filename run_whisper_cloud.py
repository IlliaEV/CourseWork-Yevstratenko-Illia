"""Крок 4. Хмарний Whisper через API (потрібен інтернет і власний API-ключ)."""
import io, os, sys, time
import requests
import soundfile as sf
from common import SAMPLE_RATE, base_parser, run_engine

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "whisper-large-v3-turbo"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "whisper-1"),
}


def make_transcriber(base, key, model, patient=False):
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key}"
    try:  # з'єднання встановлюємо заздалегідь, не витрачаючи ліміт запитів на розпізнавання
        session.get(base + "/models", timeout=30)
    except requests.RequestException:
        pass

    def transcribe(audio):
        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        wav = buf.getvalue()
        for attempt in range(1000 if patient else 6):
            t = time.perf_counter()
            r = session.post(base + "/audio/transcriptions", timeout=60,
                             files={"file": ("audio.wav", wav, "audio/wav")},
                             data={"model": model, "language": "uk", "temperature": "0",
                                   "response_format": "json"})
            dt = time.perf_counter() - t
            if r.status_code == 200:
                return r.json()["text"].strip(), dt, dt  # очікування лімітів не враховано
            if r.status_code not in (429, 500, 502, 503):
                sys.exit(f"Помилка API {r.status_code}: {r.text[:300]}")
            wait = float(r.headers.get("retry-after", 2 ** min(attempt, 4) * 3))
            if wait > 120 and patient:
                print(f"Добовий ліміт вичерпано, чекаю {wait / 60:.0f} хв. Замір продовжиться сам; "
                      "зупинити: Kernel -> Interrupt Kernel.", flush=True)
            elif wait > 120:
                sys.exit(f"Ліміт сервісу вичерпано: він просить зачекати {wait / 60:.0f} хв "
                         f"(код {r.status_code}). Запустіть клітинку пізніше або завтра: "
                         "замір продовжиться з місця зупинки.")
            print(f"Ліміт або тимчасова помилка ({r.status_code}), чекаю {wait:.0f} с", flush=True)
            time.sleep(wait)
        sys.exit("API не відповідає. Запустіть скрипт пізніше: він продовжить з того ж місця.")
    return transcribe


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--provider", choices=PROVIDERS, default="groq")
    p.add_argument("--model", help="назва моделі, якщо типова вже недоступна")
    p.add_argument("--patient", action="store_true",
                   help="чекати відновлення добового ліміту замість зупинки")
    args = p.parse_args()
    base, env, model = PROVIDERS[args.provider]
    model = args.model or model
    key = os.environ.get(env)
    if not key:
        sys.exit(f"Задайте змінну середовища {env} зі своїм API-ключем.")
    print(f"Хмарний Whisper: {args.provider}, модель {model}. Починаю...", flush=True)
    run_engine("whisper_cloud", make_transcriber(base, key, model, args.patient), args,
               dict(model=model, provider=args.provider), warmup=False)
