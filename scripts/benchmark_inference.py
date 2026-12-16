#!/usr/bin/env python
"""Benchmark faster-whisper (CTranslate2) inference on CPU with public AMI test audio.

Measures real-time factor (RTF), latency, peak memory and WER for several compute types,
then tries batching and VAD on long audio.

    pip install faster-whisper "av<19" jiwer psutil huggingface_hub pyarrow soundfile librosa transformers
    python scripts/benchmark_inference.py --model saswattulo/whisper-small-ami-v2-ct2

    # quick smoke test
    python scripts/benchmark_inference.py --n-clips 20 --long-minutes 2 --compute-types int8

Each configuration runs in its own subprocess so peak memory (max RSS) is measured cleanly.
RTF = processing seconds / audio seconds (lower is better, below 1 is faster than real time).
HF_TOKEN is only needed if the model or dataset repo is private. Results go to --out (JSON) and stdout.
"""
import argparse, io, json, os, platform, resource, subprocess, sys, time
from pathlib import Path

AMI_REPO = "edinburghcstr/ami"


# ---------------------------------------------------------------- data
def prepare_data(args):
    """Download one AMI ihm test shard and build (a) short clips (b) one long timeline-faithful recording."""
    import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    d = Path(args.data_dir); d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    if meta_path.exists() and not args.rebuild:
        return json.loads(meta_path.read_text())

    shard = hf_hub_download(AMI_REPO, f"ihm/test-0000{args.shard}-of-00004.parquet", repo_type="dataset",
                            local_dir=str(d / "hf"), token=os.getenv("HF_TOKEN"))
    rows = pq.read_table(shard).to_pylist()
    rows = [r for r in rows if r["text"].strip() and "<" not in r["text"] and 0 < r["end_time"] - r["begin_time"] <= 30]

    def decode(r):
        arr, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
        if arr.ndim > 1: arr = arr.mean(axis=1)
        return librosa.resample(arr, orig_sr=sr, target_sr=16000) if sr != 16000 else arr

    # (a) short clips: random but seeded, from the whole shard
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rows), size=min(args.n_clips, len(rows)), replace=False)
    clips = []
    (d / "clips").mkdir(exist_ok=True)
    for i, k in enumerate(sorted(pick)):
        r = rows[int(k)]; a = decode(r); p = d / "clips" / f"{i:04d}.wav"
        sf.write(p, a, 16000)
        clips.append({"path": str(p), "text": r["text"], "seconds": len(a) / 16000})

    # (b) one long recording: a single speaker's segments placed at their true times (silence in between)
    from collections import Counter
    key = lambda r: (r["meeting_id"], r["speaker_id"])
    best = Counter(key(r) for r in rows).most_common(1)[0][0]
    segs = sorted((r for r in rows if key(r) == best), key=lambda r: r["begin_time"])
    t0 = segs[0]["begin_time"]; target = args.long_minutes * 60
    segs = [s for s in segs if s["end_time"] - t0 <= target]
    total = int((segs[-1]["end_time"] - t0) * 16000) + 1
    long_audio = np.zeros(total, dtype="float32")
    for s in segs:
        a = decode(s); st = int((s["begin_time"] - t0) * 16000)
        if st < 0 or st + len(a) > total: continue
        long_audio[st:st + len(a)] += a[: total - st]  # overlapping segments of one speaker are summed
    long_path = d / "long.wav"; sf.write(long_path, long_audio, 16000)
    speech = sum(s["end_time"] - s["begin_time"] for s in segs)
    meta = {"clips": clips, "long": {"path": str(long_path), "seconds": total / 16000, "speech_seconds": speech,
                                      "text": " ".join(s["text"] for s in segs), "meeting": best[0], "speaker": best[1]}}
    meta_path.write_text(json.dumps(meta))
    return meta


# ---------------------------------------------------------------- scoring
def wer(refs, hyps):
    import jiwer
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    n = BasicTextNormalizer()
    r = [n(x).strip() for x in refs]; h = [n(x).strip() for x in hyps]
    pairs = [(a, b) for a, b in zip(r, h) if a]
    return 100 * jiwer.wer([a for a, _ in pairs], [b for _, b in pairs])


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB


# ---------------------------------------------------------------- one config (runs in a subprocess)
def run_config(cfg):
    from faster_whisper import WhisperModel, BatchedInferencePipeline
    meta = json.loads(Path(cfg["meta"]).read_text())
    t = time.perf_counter()
    model = WhisperModel(cfg["model"], device="cpu", compute_type=cfg["compute_type"], cpu_threads=cfg["threads"])
    load_s = time.perf_counter() - t
    rss_loaded = peak_rss_mb()
    out = {"compute_type": cfg["compute_type"], "load_seconds": round(load_s, 2), "rss_after_load_mb": round(rss_loaded)}

    if cfg["task"] == "clips":
        clips = meta["clips"]
        model.transcribe(clips[0]["path"], language="en", beam_size=cfg["beam"])  # warm-up (not counted)
        lat, hyps = [], []
        for c in clips:
            t = time.perf_counter()
            segs, _ = model.transcribe(c["path"], language="en", beam_size=cfg["beam"], vad_filter=False,
                                       condition_on_previous_text=False)
            hyps.append(" ".join(s.text.strip() for s in segs))
            lat.append(time.perf_counter() - t)
        audio = sum(c["seconds"] for c in clips); proc = sum(lat)
        lat_sorted = sorted(lat)
        out.update(n=len(clips), audio_seconds=round(audio, 1), processing_seconds=round(proc, 1),
                   rtf=round(proc / audio, 4), latency_mean_s=round(proc / len(lat), 3),
                   latency_p50_s=round(lat_sorted[len(lat) // 2], 3),
                   latency_p95_s=round(lat_sorted[int(len(lat) * 0.95) - 1], 3),
                   wer_normalized=round(wer([c["text"] for c in clips], hyps), 2))
    else:  # long audio: sequential / VAD / batched
        L = meta["long"]
        kw = dict(language="en", beam_size=cfg["beam"])
        if cfg["batch"] > 1:
            pipe = BatchedInferencePipeline(model=model)
            # the batched pipeline needs VAD or explicit chunks (dicts in seconds); without VAD use fixed 30 s windows
            dur = L["seconds"]
            chunks = None if cfg["vad"] else [{"start": float(i), "end": min(i + 30.0, dur)} for i in range(0, int(dur), 30)]
            run = lambda: pipe.transcribe(L["path"], batch_size=cfg["batch"], vad_filter=cfg["vad"],
                                          clip_timestamps=chunks, **kw)
        else:
            run = lambda: model.transcribe(L["path"], vad_filter=cfg["vad"], condition_on_previous_text=False, **kw)
        t = time.perf_counter()
        segs, _ = run()
        text = " ".join(s.text.strip() for s in segs)  # generator: decoding happens here
        proc = time.perf_counter() - t
        out.update(batch=cfg["batch"], vad=cfg["vad"], audio_seconds=round(L["seconds"], 1),
                   speech_seconds=round(L["speech_seconds"], 1), processing_seconds=round(proc, 1),
                   rtf=round(proc / L["seconds"], 4), wer_normalized=round(wer([L["text"]], [text]), 2),
                   words_out=len(text.split()))
    out["peak_rss_mb"] = round(peak_rss_mb())
    return out


def spawn(cfg):
    p = subprocess.run([sys.executable, __file__, "--_worker", json.dumps(cfg)], capture_output=True, text=True)
    if p.returncode:
        return {"error": p.stderr[-500:], **{k: cfg[k] for k in ("compute_type", "task")}}
    return json.loads(p.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- main
def table(title, rows, cols):
    print(f"\n### {title}\n")
    print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, r.get("error", "")[:40])) for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="saswattulo/whisper-small-ami-v2-ct2")
    ap.add_argument("--compute-types", default="float32,int8", help="comma list; first is the WER reference")
    ap.add_argument("--n-clips", type=int, default=200)
    ap.add_argument("--long-minutes", type=float, default=10)
    ap.add_argument("--batch-sizes", default="8,16")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = all cores")
    ap.add_argument("--shard", type=int, default=0, help="AMI ihm test shard 0-3")
    ap.add_argument("--data-dir", default="bench_data")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--out", default="benchmark_results.json")
    ap.add_argument("--_worker")
    args = ap.parse_args()

    if args._worker:
        print(json.dumps(run_config(json.loads(args._worker)))); return

    import ctranslate2, faster_whisper
    meta = prepare_data(args)
    L = meta["long"]
    env = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "threads": args.threads or os.cpu_count(),
           "faster_whisper": faster_whisper.__version__, "ctranslate2": ctranslate2.__version__, "model": args.model,
           "clips": len(meta["clips"]), "clip_audio_s": round(sum(c["seconds"] for c in meta["clips"]), 1),
           "long_audio_s": round(L["seconds"], 1), "long_speech_s": round(L["speech_seconds"], 1),
           "long_source": f'{L["meeting"]}/{L["speaker"]}'}
    print(json.dumps(env, indent=1))
    base = {"meta": str(Path(args.data_dir) / "meta.json"), "model": args.model, "threads": args.threads, "beam": args.beam}
    cts = args.compute_types.split(",")

    clip_rows = [spawn({**base, "task": "clips", "compute_type": ct, "batch": 1, "vad": False}) for ct in cts]
    table("Short clips (sequential, beam %d)" % args.beam, clip_rows,
          ["compute_type", "load_seconds", "rtf", "latency_mean_s", "latency_p50_s", "latency_p95_s", "wer_normalized", "peak_rss_mb"])

    long_rows = []
    if not args.skip_long:
        for ct in cts:
            for batch, vad in [(1, False), (1, True)] + [(int(b), v) for b in args.batch_sizes.split(",") for v in (False, True)]:
                long_rows.append(spawn({**base, "task": "long", "compute_type": ct, "batch": batch, "vad": vad}))
        table("Long audio (%.0f min)" % (L["seconds"] / 60), long_rows,
              ["compute_type", "batch", "vad", "processing_seconds", "rtf", "wer_normalized", "words_out", "peak_rss_mb"])

    Path(args.out).write_text(json.dumps({"env": env, "clips": clip_rows, "long": long_rows}, indent=1))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
