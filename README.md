# Whisper fine-tuning on Kaggle (free GPU) + deployable STT API

Fine-tune OpenAI's **Whisper small** (or base) on Kaggle's free T4 GPUs, push it to the Hugging Face Hub,
convert it to **faster-whisper / CTranslate2**, and serve it as a small **FastAPI** speech-to-text API
that runs on CPU (locally, in Docker, or on Hugging Face Spaces).

```
notebooks/whisper_finetune_kaggle.ipynb   Kaggle notebook: data → train → eval → push → CT2 export
notebooks/whisper_finetune_ami.ipynb      Same pipeline on AMI meeting speech (v1)
notebooks/whisper_finetune_ami_v2.ipynb   AMI v2: more data, SpecAugment, early stopping, validation/test split
kaggle/, scripts/kaggle_push.sh           Kaggle CLI metadata + push script for the AMI run
deploy/                                   FastAPI + faster-whisper service (Dockerfile included)
```

```
Kaggle notebook ──► saswattulo/whisper-small-en       (transformers weights)
                └─► saswattulo/whisper-small-en-ct2   (CTranslate2, used by the API)
```

## Results

Whisper small on the **FLEURS `en_us`** test set (500 samples). "Normalized" uses Whisper's `BasicTextNormalizer`
(lowercase, punctuation stripped), which is the fair comparison because FLEURS references are lowercase without punctuation.

| Model | WER raw | WER normalized |
|---|---|---|
| `openai/whisper-small` (baseline, zero-shot) | 26.7 | **7.0** |
| Fine-tuned, 1,000 steps (best checkpoint, step 500) | 8.17 | 7.45 |

Takeaways:
- The big drop in *raw* WER is mostly the model learning FLEURS' transcript style (lowercase, no punctuation), not better recognition.
- On normalized WER the fine-tuned model is about the same as the baseline (slightly worse). Whisper small is already strong on
  clean read English, and FLEURS has only ~10 h per language, so the model overfits quickly (train loss ≈ 0.007 by step 1,000).
- Fine-tuning pays off most on audio Whisper is weak at: a specific accent, domain vocabulary, noisy recordings, or a lower-resource language.
  The notebook supports any FLEURS language and your own audio (`audiofolder`).

Test run: 1,000 steps, batch 16, fp16, one T4, about 47 minutes.

## AMI meeting speech results

Whisper small fine-tuned on English meeting speech from [AMI](https://huggingface.co/datasets/edinburghcstr/ami) (`ihm`, headset mics).
Model: [`saswattulo/whisper-small-ami-v2`](https://huggingface.co/saswattulo/whisper-small-ami-v2).

**v2 on the held-out AMI test split (2,000 samples, same samples for both models):**

| Model | WER raw | WER normalized | Test loss |
|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 44.92 | 22.36 | 1.59 |
| **whisper-small-ami-v2** (best checkpoint on validation) | **12.09** | **12.02** | **0.228** |

Normalized WER drops 46% relative (22.36 → 12.02); raw WER drops 73% (most of the raw gap is output style: the base model writes cased,
punctuated text, the AMI references are lowercase). The best validation normalized WER was 8.54, but that split chose the checkpoint,
so the test numbers above are the ones to quote.

Run: 20 of 42 train shards, LR 5e-6, SpecAugment, early stopping (patience 2) which ended training at step 2,000 of a 6,000 step budget.

v1 (5 shards, 1,600 steps) scored 12.7 raw / 12.8 normalized, but on a validation set that also picked its checkpoint and with a
different zero-shot baseline (48.69 / 24.46), so it is not directly comparable to v2. The Hugging Face model card text is in
[docs/model_card_ami_v2.md](docs/model_card_ami_v2.md).

## Inference benchmark (CPU, CTranslate2)

`scripts/benchmark_inference.py` measures real-time factor (RTF = processing time / audio time, lower is better), latency, peak memory
and WER for `saswattulo/whisper-small-ami-v2-ct2`, using public AMI `ihm` test audio. Each config runs in its own process so peak memory is clean.

```bash
pip install -r requirements.txt
python scripts/benchmark_inference.py                      # about 30-40 min on 4 cores, faster on more
python scripts/benchmark_inference.py --n-clips 20 --long-minutes 2 --compute-types int8   # quick check
```

Results below were measured on a 4-core x86 cloud VM (faster-whisper 1.2.1, CTranslate2 4.9.3, beam 5, English).
Your 12-core laptop should be noticeably faster, so run the script there for your own numbers. Raw data: [benchmarks/cpu_4core_ami_v2.json](benchmarks/cpu_4core_ami_v2.json).
There is no fp16 on CPU, so `float32` is the full-precision reference.

**Short clips** (150 random AMI test utterances, 312 s of audio, average 2 s each, one at a time)

| Compute type | RTF | Mean latency | p95 latency | WER (normalized) | Peak memory |
|---|---|---|---|---|---|
| float32 | 1.28 | 2.65 s | 8.0 s | 16.5 | 2.2 GB |
| **int8** | **0.68** | **1.41 s** | **2.1 s** | 17.2 | **1.6 GB** |

int8 is about 1.9x faster and uses about 27% less memory. The WER difference (+0.7 absolute) is on 150 clips, so treat it as small and noisy, not a measured regression.
RTF is above 1 for short clips because Whisper always encodes a padded 30 s window, so a 2 s clip costs almost as much as a 30 s one. For short utterances, batch several requests or keep them short in count, not length.

**Long audio** (9.5 min of one speaker from meeting EN2002a, real timing with silences, 148 s of actual speech)

| Mode | float32 RTF | int8 RTF | int8 WER | int8 time for 9.5 min |
|---|---|---|---|---|
| Sequential, no VAD | 0.165 | 0.090 | 11.2 | 51 s |
| Sequential + VAD | 0.181 | 0.045 | 14.4 | 26 s |
| Batched (8), fixed 30 s chunks | 0.066 | 0.054 | 17.6 | 31 s |
| Batched (8) + VAD | 0.032 | 0.026 | 13.8 | 15 s |
| Batched (16) + VAD | 0.035 | 0.025 | 13.8 | 14 s |

Takeaways:
- Everything is faster than real time on long audio. The best setup, int8 with batching and VAD, runs about 40x real time on 4 cores (RTF 0.025).
- VAD matters most on audio with silence (here only 26% of the audio is speech): it skips the silence and halves the time.
- Batch size 8 and 16 perform the same on 4 cores. Batch 16 can use much more memory without VAD (2.8 GB), so use 8.
- Batched mode with fixed chunks drops words (437 vs 483 words out, WER 17.6 vs 11.2): cutting mid-sentence hurts. Batched with VAD cuts at pauses and is fine. Do not use batching without VAD.
- Sequential decoding without VAD scored best on WER here (11.2), but VAD variants differ by a few points. One speaker over 9.5 minutes is a small sample, so the WER ranking between modes is only a rough signal.
- Memory: int8 about 1.6 GB peak, float32 2.2 to 3.7 GB (batch 16 without VAD).

To use this in the API: `deploy/app.py` already uses int8 and VAD. For long files, wrap the model in `faster_whisper.BatchedInferencePipeline` and call `transcribe(..., batch_size=8, vad_filter=True)`.

## Edge model: Whisper tiny + LoRA + GGML 4-bit (whisper.cpp)

Goal: a ~40 MB, CPU-only, domain-adapted model, to compare with Whisper small + CTranslate2 int8 (about 2x-4x larger). Not a streaming model; it is an offline one.

- `notebooks/whisper_tiny_lora_ami_edge.ipynb` (run with `scripts/kaggle_push.sh edge`): `openai/whisper-tiny`, LoRA (r=16, q/v) on AMI `ihm`, early stopping on validation WER, one-time test evaluation vs the zero-shot baseline, **hallucination checks** (silence/noise clips, output/reference length ratio, repetition loops), adapter merge, GGML conversion and quantization (`q4_k`, `q5_k`, `q4_0`, `q5_0`, `q8_0`). It records GPU, wall time and peak GPU memory in `results_edge_tiny.json`.
- `scripts/benchmark_ggml.py`: CPU RTF, peak memory, size and WER of the quantized files with `whisper-cli`, on the same AMI clips as `benchmark_inference.py` (use the same `--threads` and `--n-clips` for a fair comparison).
- whisper.cpp has no mixed `Q4_K_M`; see the k-quant note below.
**Results** (raw data in `benchmarks/edge_tiny_ami.json`)

Training on one Kaggle T4: 4,000 steps, about 50 min, 2.8 GB peak GPU memory, 0.6% of parameters trained (LoRA r=16, alpha=16, q/v). Best validation normalized WER 14.8. Test split, 2,000 samples, same samples for both:

| Model | Test WER raw | Test WER normalized |
|---|---|---|
| whisper-tiny zero-shot | 49.85 | 30.59 |
| whisper-tiny + LoRA | 18.94 | 19.46 |

Full-data run (all 42 `ihm` train shards, 7,500 of 8,000 steps, best step 6,000, 85 min on a T4): test normalized WER **18.62** (raw 18.87), against 19.46 for the 20-shard run. Quantized files load for `q8_0`, `q5_0`, `q4_0`; `q4_k`/`q5_k` are flagged unloadable by the notebook. The CPU numbers below were measured on the 20-shard model.

Hallucination probe (50 digital-silence + 50 noise clips, 500 test clips): both models write something for 100% of silence/noise clips. Zero-shot writes "you"; the LoRA model writes AMI-style backchannels ("mm-hmm"), so it is not fixed and a VAD in front is still needed. Length ratio (output/reference words): 0.95 zero-shot, 1.02 LoRA; repetition loops 0% vs 0.2%.

CPU benchmark, 4 cores, 4 threads, beam 5, 100 AMI test clips (217 s of audio), same clips for all rows. RTF excludes model load. One run each, so differences of a few points in WER or 20% in RTF are noise:

| Model | Size | Peak RSS | RTF | WER normalized |
|---|---|---|---|---|
| Whisper small (full fine-tune v2), CT2 int8 | not measured | 987 MB | 0.53 | 16.55 |
| Tiny + LoRA, GGML fp16 | 74 MiB | 173 MB | 0.14 | 23.98 |
| Tiny + LoRA, GGML q8_0 | 41.5 MiB | 141 MB | 0.11 | 24.40 |
| Tiny + LoRA, GGML q5_0 | 28.5 MiB | 126 MB | 0.21 | 25.25 |
| Tiny + LoRA, GGML q4_0 | 24.1 MiB | 122 MB | 0.12 | 31.56 |
| Tiny + LoRA, GGML q4_k | 24.1 MiB | | | **file does not load** |

Takeaways: the ~40 MB class costs about 7.5 WER points against Whisper small, in exchange for about 5x lower RTF and 7x less memory. `q8_0` is free, `q5_0` costs about 1 point, `q4_0` costs about 7 points. The k-quants (`q4_k`, `q5_k`) produce a file but whisper.cpp cannot load it (tensor width 384 is not a multiple of 256), so `q4_k` is not an option for Whisper tiny. The notebook now loads every quantized file to catch this.

**Using it (CPU, with VAD)**

The quantized files (`q8_0`, `q5_0`) are in the private Hub repo `saswattulo/whisper-tiny-ami-lora` under `ggml/`, next to the merged model and the LoRA adapter.

```bash
# build whisper.cpp PORTABLY: a -march=native build crashed with "illegal instruction" (AVX512/AMX) on our cloud CPU
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
cmake --build build -j --target whisper-cli
sh models/download-vad-model.sh silero-v5.1.2 .
python scripts/edge_transcribe.py meeting.mp3 --cli build/bin/whisper-cli \
    --model ggml-tiny-ami-q8_0.bin --vad-model ggml-silero-v5.1.2.bin
```

Findings on the VAD and hallucination (single runs, one 106 s AMI recording with 13 s of speech; numbers are for orientation):
- The HF hallucination probe above overstates the problem for deployment: whisper.cpp's default thresholds already return empty text for digital silence and noise (0/20 silence and 0/20 noise clips produced text, with and without VAD).
- On a long recording with gaps, though, the plain model invents text in the silent stretches ("uh-huh" repeated every 30 s) and takes RTF 0.111. With `--vad` the same file gives RTF 0.012 (about 9x faster) and only the real speech.
- On already-cut short clips the VAD hurts (WER 24.4 to 31-34 on the 100-clip set), as it trims the edges of very short segments. Use it for long recordings, not pre-segmented clips.
- Browser: whisper.cpp also builds to WebAssembly and reads these same GGML files, so `q5_0` (28.5 MiB) or `q8_0` can be tried there later without re-exporting. A WASM demo is not built yet.

### FLEURS accuracy of the edge models (en_us test, first 300 clips, CPU, normalized WER)

| Model | Size | WER normalized |
|---|---|---|
| Whisper small, stock, GGML q5_1 | 181 MiB | **6.65** |
| Whisper base, stock, GGML q5_1 | 56.9 MiB | 9.66 |
| TinyASR English pack (INT4) | 35 MiB | 9.90 |
| Whisper tiny, stock, GGML fp16 | 74.1 MiB | 13.15 |
| Whisper tiny, stock, GGML q5_1 | 30.7 MiB | 15.03 |
| Tiny + LoRA on AMI, 42 shards, GGML q8_0 / q5_0 | 41.5 / 28.5 MiB | 22.91 / 23.84 |
| Tiny + LoRA on AMI, 20 shards, GGML q8_0 / q5_0 | 41.5 / 28.5 MiB | 22.84 / 23.47 |
| Tiny + LoRA on FLEURS + AMI (lr 3e-4), GPU eval on full FLEURS test | 28-41 MiB | 16.82 (zero-shot tiny on the same set: 14.43) |

AMI-only fine-tuning makes tiny forget read speech. Mixing in FLEURS train helps (22.8 to 16.8) but does not beat zero-shot tiny: the best validation score came at step 500 both times, then it overfits the small FLEURS train set (lr 1e-3 was worse still: FLEURS 20.84, AMI 31.65). The mixed model scores AMI 24.31 (AMI-only: 18.62, zero-shot 30.59). Fine-tuning tiny on FLEURS alone does not improve FLEURS; for general read-speech accuracy the lever is a larger stock model (base q5_1 is 9.66 at 57 MiB, about 2x the size), or much more varied training data. Scripts: `scripts/benchmark_fleurs_ggml.py`.

### TinyASR vs Whisper on the same clips

Telegram's TinyASR (English pack `en-es-it-pt`, 35.2 MiB INT4, plus a 2.1 MiB VAD, Rust runtime, `en` forced) scored with `scripts/benchmark_tinyasr.py` on the same 300 FLEURS en_us test clips and 100 AMI ihm test clips as the Whisper rows, same normalizer, 4 cores, 4 threads. RTF is decode time only; Whisper RTF is from `whisper-cli` without model load, where very short clips are padded to 30 s (penalizes Whisper on the AMI clips).

| Model | Size | FLEURS WER | AMI WER | RTF (AMI clips) | Peak RSS |
|---|---|---|---|---|---|
| TinyASR en-es-it-pt (INT4) | 35 + 2 MiB | 9.90 | 29.03 | 0.028 | ~90-125 MB |
| Whisper base stock q5_1 | 57 MiB | **9.66** | 31.84 | 0.53 | 194 MB |
| Whisper tiny stock q5_1 | 31 MiB | 15.03 | 34.22 | 0.27 | 128 MB |
| Whisper tiny + LoRA AMI (ours) q8_0 | 41.5 MiB | 22.84 | **24.4** | 0.11-0.20 | 141 MB |

On read English (FLEURS) stock Whisper base q5_1 and TinyASR are tied (9.66 vs 9.90, 300 clips, so the gap is noise). TinyASR is smaller (37 vs 57 MiB) and about 10-20x faster on CPU. On AMI meetings our AMI-tuned tiny is best (24.4); TinyASR is 3 points better than stock base. TinyASR's own README reports 7.8 WER on FLEURS English; that is a different subset and scoring, so not comparable to these numbers.

## 1. Fine-tune on Kaggle

1. Create a new Kaggle notebook and **File → Import Notebook** → upload `notebooks/whisper_finetune_kaggle.ipynb`.
2. **Settings → Accelerator → GPU T4 x2**, and **Internet on** (phone verification is required for both).
3. Optional (recommended): **Add-ons → Secrets** → add `HF_TOKEN`, a Hugging Face *write* token. In the Config cell set
   `PUSH_TO_HUB = True` and `HUB_MODEL_ID = "<your-hf-username>/whisper-small-en"`.
4. Edit the **Config** cell: `MODEL_NAME`, `LANGUAGE`, `FLEURS_CONFIG` (e.g. `en_us`, `hi_in`, `bn_in`), `MAX_STEPS`
   (1000 for a quick test, ~4000 for a real run).
5. **Save Version → Save & Run All (Commit)** so it keeps running in the background (up to 12 h).

Notes:
- Data: Google **FLEURS** loaded from the Hub's parquet conversion (one language folder only). Common Voice is no longer on
  the Hugging Face Hub. To use your own audio, upload a Kaggle Dataset with audio files + `metadata.csv`
  (`file_name,transcription`) and set `DATA_SOURCE = "audiofolder"`.
- Uses Kaggle's preinstalled `datasets` (don't reinstall it mid-session) and decodes audio with `soundfile` + `librosa`.
- **Resuming:** with `PUSH_TO_HUB`, the latest checkpoint is pulled from the Hub on start-up. Without it, attach the previous
  version's output as input and the notebook continues from the newest `checkpoint-*`. A time guard saves and stops before the 12 h cap.
- The last cell, **Export for deployment**, converts the model to CTranslate2 and pushes `<HUB_MODEL_ID>-ct2`.

## 1b. Run the AMI notebook from your terminal (Kaggle CLI)

`kaggle/kernel-metadata.json` + `scripts/kaggle_push.sh` push `notebooks/whisper_finetune_ami.ipynb` as the private kernel
`saswattulo/whisper-small-ami` (GPU and Internet on). Run these on your own machine.

One-time setup:
1. `pip install kaggle`
2. Kaggle → Settings → **Create New Token**, save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`, then `chmod 600 ~/.kaggle/kaggle.json`.
3. Add `HF_TOKEN` (a Hugging Face write token) once as a Kaggle Secret in the UI: open the notebook → **Add-ons → Secrets**, and attach it to the notebook.
   Secrets can't be set through the CLI, and no token belongs in this repo.

Run and monitor:
```bash
./scripts/kaggle_push.sh                                   # push and start the run
kaggle kernels status saswattulo/whisper-small-ami         # queued / running / complete / error
kaggle kernels output saswattulo/whisper-small-ami -p ./kaggle_output   # download logs and outputs
```

### AMI v2

`./scripts/kaggle_push.sh v2` pushes `notebooks/whisper_finetune_ami_v2.ipynb` as its own kernel `saswattulo/whisper-small-ami-v2`
(metadata in `kaggle/kernel-metadata-v2.json`) and pushes the model to `saswattulo/whisper-small-ami-v2`. v1 is left untouched.
Changes vs v1: 20 of 42 train shards (on-the-fly features), LR 5e-6 + weight decay, SpecAugment, early stopping (patience 2 on
normalized WER), best checkpoint chosen on the AMI **validation** split, and the final WER reported once on the AMI **test** split
(2,000 samples), next to the zero-shot baseline on the same samples. Results are written to `results_v2.json`. The v1 numbers
(12.80 normalized) were measured on the split also used for checkpoint selection, so compare to the v2 test numbers with that in mind.
v2 results are in [AMI meeting speech results](#ami-meeting-speech-results).
Status/output: `kaggle kernels status saswattulo/whisper-small-ami-v2`.

Caveat: the metadata only says `enable_gpu: true`. Kaggle picks the accelerator type, so for T4 x2 you may need to open the kernel
in the UI (**Settings → Accelerator**) and choose it, then **Save & Run All**. Check the Secret is attached there too.

## 2. Run the API locally

```bash
cd deploy
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_TOKEN=hf_xxx                                  # only needed if the model repo is private
uvicorn app:app --port 8000
```

Open http://localhost:8000/docs, or:

```bash
curl -F "file=@sample.wav" http://localhost:8000/transcribe
# {"text": "...", "segments": [...], "audio_seconds": 3.2, "processing_seconds": 0.9}
```

Docker:

```bash
docker build -t whisper-stt deploy
docker run -p 8000:8000 -e HF_TOKEN=hf_xxx -v whisper-cache:/data/hf whisper-stt
```

## 3. Deploy on Hugging Face Spaces (free CPU)

1. huggingface.co → **New Space** → SDK **Docker** → Blank, free CPU hardware.
2. Upload `deploy/app.py`, `deploy/requirements.txt` and `deploy/Dockerfile`.
3. Space **Settings → Variables and secrets**: secret `HF_TOKEN` (if the model is private), variable `PORT` = `7860`.
4. The API is served at `https://<user>-<space>.hf.space/docs`.

Settings (`MODEL`, `DEVICE`, `COMPUTE_TYPE`, `LANGUAGE`, `MAX_UPLOAD_MB`, ...) and more notes are in [deploy/README.md](deploy/README.md).
The fine-tuned model outputs lowercase text without punctuation (FLEURS style). For normal cased, punctuated output,
set `MODEL=Systran/faster-whisper-small`.

## Tech

PyTorch · 🤗 Transformers `Seq2SeqTrainer` · 🤗 Datasets · `evaluate`/`jiwer` · CTranslate2 · faster-whisper · FastAPI · Docker

## Secrets

No tokens are stored in this repo. The notebook reads `HF_TOKEN` from Kaggle Secrets; the API reads it from the environment.

## License

[MIT](LICENSE)
