"""Крок 3. Whisper локально (ONNX, int8): контрольний замір на тому самому комп'ютері."""
import time
import numpy as np
import sherpa_onnx
from common import pending, MODELS, SAMPLE_RATE, base_parser, run_engine


def load(size, threads):
    d = MODELS / f"sherpa-onnx-whisper-{size}"
    enc, dec = d / f"{size}-encoder.int8.onnx", d / f"{size}-decoder.int8.onnx"
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(enc), decoder=str(dec), tokens=str(d / f"{size}-tokens.txt"),
        language="uk", task="transcribe", num_threads=threads)
    return rec, (enc.stat().st_size + dec.stat().st_size) / 2**20


def make_transcriber(rec):
    def transcribe(audio):
        t = time.perf_counter()
        stream = rec.create_stream()
        # Нові версії sherpa-onnx обмежують довжину тексту (6 токенів/с), а для
        # української цього замало: відповідь обрізається. Піднімаємо ліміт.
        try:
            stream.set_option("max_tokens_per_second", "15")
        except Exception:
            pass  # старі версії такого параметра не мають
        stream.accept_waveform(SAMPLE_RATE, audio.astype(np.float32) / 32768)
        rec.decode_stream(stream)
        dt = time.perf_counter() - t
        return stream.result.text.strip(), dt, dt  # розпізнає лише після кінця фрази
    return transcribe


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--size", choices=["base", "turbo"], default="turbo")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if not pending(f"whisper_{args.size}", args)[0]:
        raise SystemExit
    t = time.perf_counter()
    rec, size_mb = load(args.size, args.threads)
    loaded = time.perf_counter() - t
    run_engine(f"whisper_{args.size}", make_transcriber(rec), args,
               dict(model=f"whisper-{args.size} int8", load_time=round(loaded, 2),
                    size_mb=round(size_mb), threads=args.threads))
