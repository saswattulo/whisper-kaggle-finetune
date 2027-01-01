#!/usr/bin/env python
"""Benchmark whisper.cpp (GGML) models on CPU with the same AMI test clips as benchmark_inference.py.

    # 1. build whisper.cpp once:  cmake -B build && cmake --build build -j --config Release
    # 2. run (models can be any ggml-*.bin, e.g. the tiny q4_k file from the edge notebook)
    python scripts/benchmark_ggml.py --cli whisper.cpp/build/bin/whisper-cli \
        --models ggml-tiny-ami-q4_k.bin ggml-tiny-ami-q5_0.bin --threads 4

Reports per model: file size, RTF (decoding only: model load time is taken out of whisper-cli's own timings),
peak memory of the whisper-cli process (max RSS), and normalized WER. The clips are built by benchmark_inference.prepare_data,
so numbers are comparable with the CTranslate2 run (`python scripts/benchmark_inference.py --compute-types int8`)
when --n-clips, --shard and --data-dir match. Use the same --threads for both.
"""
import argparse, json, os, platform, re, resource, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_inference import prepare_data, wer   # same data + scoring as the CT2 benchmark


def run_model(cli, model, clips, threads, vad_model=None):
    lat, hyps, audio = [], [], 0.0
    for c in clips:
        cmd = [cli, "-m", model, "-f", c["path"], "-l", "en", "-nt", "-t", str(threads)]
        if vad_model:
            cmd += ["--vad", "-vm", vad_model]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-300:])
        load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", p.stderr)
        total = re.search(r"total time\s*=\s*([\d.]+)\s*ms", p.stderr)
        if not (load and total):
            raise RuntimeError("could not parse whisper-cli timings; check the binary version")
        lat.append((float(total[1]) - float(load[1])) / 1000)
        hyps.append(" ".join(p.stdout.split()))
        audio += c["seconds"]
    lat_sorted = sorted(lat)
    return {"n": len(clips), "audio_seconds": round(audio, 1), "processing_seconds": round(sum(lat), 1),
            "rtf": round(sum(lat) / audio, 4), "latency_p50_s": round(lat_sorted[len(lat) // 2], 3),
            "latency_p95_s": round(lat_sorted[max(0, int(len(lat) * 0.95) - 1)], 3),
            "wer_normalized": round(wer([c["text"] for c in clips], hyps), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True, help="path to whisper.cpp whisper-cli binary")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-clips", type=int, default=200)
    ap.add_argument("--long-minutes", type=float, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--data-dir", default="bench_data")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--vad-model", help="ggml Silero VAD file (whisper.cpp models/download-vad-model.sh silero-v5.1.2): enables --vad")
    ap.add_argument("--out", default="benchmark_ggml_results.json")
    ap.add_argument("--_one")
    args = ap.parse_args()

    if args._one:   # subprocess: isolates max RSS (RUSAGE_CHILDREN covers the whisper-cli runs) per model
        cfg = json.loads(args._one)
        meta = json.loads(Path(cfg["meta"]).read_text())
        out = run_model(cfg["cli"], cfg["model"], meta["clips"], cfg["threads"], cfg.get("vad_model"))
        out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
        print(json.dumps(out)); return

    meta = prepare_data(args)
    meta_path = str(Path(args.data_dir) / "meta.json")
    rows = []
    for m in args.models:
        cfg = {"cli": args.cli, "model": m, "threads": args.threads, "meta": meta_path, "vad_model": args.vad_model}
        p = subprocess.run([sys.executable, __file__, "--cli", args.cli, "--models", m, "--_one", json.dumps(cfg)],
                           capture_output=True, text=True)
        row = {"model": os.path.basename(m), "size_mib": round(os.path.getsize(m) / 2**20, 1), "threads": args.threads, "vad": bool(args.vad_model)}
        row.update(json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"error": p.stderr[-300:]})
        rows.append(row); print(json.dumps(row))
    env = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "clips": len(meta["clips"])}
    Path(args.out).write_text(json.dumps({"env": env, "results": rows}, indent=1))
    cols = ["model", "size_mib", "rtf", "latency_p50_s", "peak_rss_mb", "wer_normalized"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows: print("| " + " | ".join(str(r.get(c, r.get("error", "")[:40])) for c in cols) + " |")


if __name__ == "__main__":
    main()
