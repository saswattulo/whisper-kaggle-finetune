#!/usr/bin/env python
"""Score TinyASR (Telegram, Rust runtime) on the SAME clips as our Whisper/GGML benchmarks: FLEURS en_us test and AMI ihm test clips.

One-time setup (TinyASR's repo has no CLI, so scripts/tinyasr_bench.rs is a tiny example program for it):
    git clone https://github.com/dkaraush/tinyasr && cd tinyasr
    cp <this repo>/scripts/tinyasr_bench.rs examples/bench.rs && cargo build --release --example bench
    hf download TelegramMessenger/TinyASR models/en-es-it-pt.tzf.gz models/silero_vad.onnx.gz   # then gunzip both

    python scripts/benchmark_tinyasr.py --bin tinyasr/target/release/examples/bench --asr en-es-it-pt.tzf --vad silero_vad.onnx \\
        --fleurs-n 300 --ami-dir bench_data --ami-n 100

WER uses the same normalizer and references as benchmark_fleurs_ggml.py / benchmark_ggml.py. RTF = decode time (model already loaded) / audio.
"""
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))


def run(bin_, asr, vad, threads, clips):
    """clips: list of float32 16k mono arrays. Returns (texts, decode_seconds_list, peak_rss_mb of the TinyASR process)."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, a in enumerate(clips):
            p = Path(d) / f"{i}.f32"; np.asarray(a, dtype="<f4").tofile(p); paths.append(str(p))
        lst = Path(d) / "list.txt"; lst.write_text("\n".join(paths) + "\n")
        out = Path(d) / "out.txt"
        with open(lst) as fi, open(out, "w") as fo:
            pr = subprocess.Popen([bin_, asr, vad, str(threads), "en"], stdin=fi, stdout=fo, stderr=subprocess.PIPE, text=True)
            hwm = 0
            while pr.poll() is None:   # peak RSS of the child itself (VmHWM); ru_maxrss of children would include the forked parent's memory
                try:
                    for l in open(f"/proc/{pr.pid}/status"):
                        if l.startswith("VmHWM"): hwm = max(hwm, int(l.split()[1]))
                except OSError: pass
                time.sleep(0.05)
            err = pr.stderr.read()
        if pr.returncode:
            raise RuntimeError(err[-400:])
        rows = [l.split("\t") for l in out.read_text().splitlines() if "\t" in l]
    return [r[1] for r in rows], [float(r[2]) for r in rows], hwm / 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True); ap.add_argument("--asr", required=True); ap.add_argument("--vad", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fleurs-n", type=int, default=300); ap.add_argument("--fleurs-dir", default="fleurs_data")
    ap.add_argument("--ami-dir", default="bench_data"); ap.add_argument("--ami-n", type=int, default=100)
    ap.add_argument("--out", default="tinyasr_results.json")
    a = ap.parse_args()
    import jiwer
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    from benchmark_fleurs_ggml import load as load_fleurs
    from benchmark_inference import wer as ami_wer
    norm = BasicTextNormalizer(); out = {}

    data = load_fleurs(a.fleurs_n, a.fleurs_dir)
    texts, secs, rss = run(a.bin, a.asr, a.vad, a.threads, [d[0] for d in data])
    refs = [norm(d[2]).strip() for d in data]; hyp = [norm(t).strip() for t in texts]
    keep = [i for i, r in enumerate(refs) if r]; audio = sum(len(d[0]) for d in data) / 16000
    out["fleurs"] = {"n": len(data), "wer_normalized": round(100 * jiwer.wer([refs[i] for i in keep], [hyp[i] for i in keep]), 2),
                     "rtf": round(sum(secs) / audio, 4), "peak_rss_mb": round(rss) if rss else None, "examples": list(zip([d[2] for d in data[:3]], texts[:3]))}
    print("FLEURS", json.dumps({k: v for k, v in out["fleurs"].items() if k != "examples"}))

    meta = json.loads((Path(a.ami_dir) / "meta.json").read_text())["clips"][:a.ami_n]
    clips = [sf.read(c["path"], dtype="float32")[0] for c in meta]
    texts, secs, rss = run(a.bin, a.asr, a.vad, a.threads, clips)
    out["ami"] = {"n": len(meta), "wer_normalized": round(ami_wer([c["text"] for c in meta], texts), 2),
                  "rtf": round(sum(secs) / sum(c["seconds"] for c in meta), 4), "peak_rss_mb": round(rss) if rss else None}
    print("AMI", json.dumps(out["ami"]))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
