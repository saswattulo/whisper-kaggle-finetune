#!/usr/bin/env python
"""Transcribe an audio file on CPU with the edge model (Whisper tiny + LoRA, GGML) and whisper.cpp's Silero VAD.

    # one-time: build whisper.cpp PORTABLY and fetch the VAD model (see README, "Edge model")
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
    cmake --build build -j --target whisper-cli
    sh models/download-vad-model.sh silero-v5.1.2 .

    python scripts/edge_transcribe.py meeting.mp3 --cli whisper.cpp/build/bin/whisper-cli \
        --model ggml-tiny-ami-q8_0.bin --vad-model ggml-silero-v5.1.2.bin

The VAD cuts out silence before the model sees it (faster on long recordings, no text invented from gaps).
Any format PyAV can read works: the audio is converted to 16 kHz mono wav first.
Prints "[start --> end] text" lines (timestamps from whisper.cpp) and the real-time factor on stderr.
"""
import argparse, subprocess, sys, tempfile, time
from pathlib import Path


def to_wav16k(src, dst):
    import av, numpy as np, soundfile as sf
    chunks = []
    with av.open(str(src)) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for f in c.decode(audio=0):
            for r in rs.resample(f): chunks.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None): chunks.append(r.to_ndarray().reshape(-1))
    a = np.concatenate(chunks); sf.write(dst, a, 16000); return len(a) / 16000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio"); ap.add_argument("--cli", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--vad-model", help="ggml Silero VAD file; omit to run without VAD")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--language", default="en")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"; secs = to_wav16k(a.audio, wav)
        cmd = [a.cli, "-m", a.model, "-f", str(wav), "-l", a.language, "-t", str(a.threads)]
        if a.vad_model: cmd += ["--vad", "-vm", a.vad_model]
        t = time.perf_counter(); p = subprocess.run(cmd, capture_output=True, text=True); dt = time.perf_counter() - t
    if p.returncode:
        sys.exit(f"whisper-cli failed (rc {p.returncode}). If rc is 132 (illegal instruction), rebuild whisper.cpp with -DGGML_NATIVE=OFF.\n{p.stderr[-300:]}")
    print(p.stdout.strip()); print(f"\n{secs:.1f} s audio in {dt:.1f} s (RTF {dt/secs:.3f})", file=sys.stderr)


if __name__ == "__main__":
    main()
