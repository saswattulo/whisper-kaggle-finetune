#!/usr/bin/env python
"""WER of whisper.cpp (GGML) models on FLEURS en_us test, CPU. Compare edge models with stock ones.

    python scripts/benchmark_fleurs_ggml.py --cli build/bin/whisper-cli --models ggml-tiny.bin ggml-tiny-ami-q8_0.bin -n 300

Reports raw WER (as printed) and normalized WER (Whisper BasicTextNormalizer). FLEURS references are lowercase without
punctuation, so raw WER mostly measures style; normalized WER is the fair number.
"""
import argparse, io, json, os, re, subprocess, tempfile, time
from pathlib import Path


def load(n, data_dir):
    import soundfile as sf, librosa, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("google/fleurs", "en_us/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=data_dir)
    rows = pq.read_table(p).to_pylist()[:n]
    out = []
    for r in rows:
        a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if a.ndim > 1: a = a.mean(axis=1)
        if sr != 16000: a = librosa.resample(a, orig_sr=sr, target_sr=16000)
        out.append((a, r.get("raw_transcription") or r["transcription"], r["transcription"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("-n", type=int, default=300); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data-dir", default="fleurs_data"); ap.add_argument("--out", default="fleurs_ggml.json")
    a = ap.parse_args()
    import jiwer, soundfile as sf
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    norm = BasicTextNormalizer()
    data = load(a.n, a.data_dir)
    tmp = tempfile.mkdtemp(); wavs = []
    for i, (au, _, _) in enumerate(data):
        w = Path(tmp) / f"{i}.wav"; sf.write(w, au, 16000); wavs.append(w)
    secs = sum(len(d[0]) for d in data) / 16000
    rows = []
    for m in a.models:
        hyps, t = [], time.perf_counter()
        for w in wavs:
            p = subprocess.run([a.cli, "-m", m, "-f", str(w), "-l", "en", "-nt", "-t", str(a.threads)], capture_output=True, text=True)
            hyps.append(" ".join(p.stdout.split()))
        dt = time.perf_counter() - t
        refs_raw = [d[1] for d in data]; refs_norm = [norm(d[2]).strip() for d in data]
        hn = [norm(h).strip() for h in hyps]; keep = [i for i, r in enumerate(refs_norm) if r]
        row = {"model": os.path.basename(m), "size_mib": round(os.path.getsize(m) / 2**20, 1), "n": len(data), "audio_s": round(secs),
               "wer_raw": round(100 * jiwer.wer([d[2] for d in data], hyps), 2),
               "wer_normalized": round(100 * jiwer.wer([refs_norm[i] for i in keep], [hn[i] for i in keep]), 2),
               "rtf_incl_load": round(dt / secs, 3), "examples": [[data[i][2], hyps[i]] for i in range(3)]}
        rows.append(row); print(json.dumps({k: v for k, v in row.items() if k != "examples"}))
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
