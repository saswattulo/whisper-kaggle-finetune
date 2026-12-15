# Whisper fine-tuning on Kaggle (free GPU) + deployable STT API

Fine-tune OpenAI's **Whisper small** (or base) on Kaggle's free T4 GPUs, push it to the Hugging Face Hub,
convert it to **faster-whisper / CTranslate2**, and serve it as a small **FastAPI** speech-to-text API
that runs on CPU (locally, in Docker, or on Hugging Face Spaces).

```
notebooks/whisper_finetune_kaggle.ipynb   Kaggle notebook: data → train → eval → push → CT2 export
notebooks/whisper_finetune_ami.ipynb      Same pipeline on AMI meeting speech
docs/model_card_ami.md                    Hugging Face model card text for saswattulo/whisper-small-ami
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

### AMI meeting speech (Whisper small, run on Dec 15, 2026)

Harder, conversational English: `edinburghcstr/ami`, `ihm` (headset mics), 5 of 42 train shards (about 13k clips), labels
lowercased. 1,600 steps (about 2 epochs), batch 16, fp16, one Kaggle T4, **1 h 09 min** of training.
Eval: 500 clips from the AMI `test` split, same clips for baseline and fine-tuned model.

| Model | WER raw | WER normalized | Eval loss |
|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 48.69 | 24.46 | 1.65 |
| Fine-tuned, 1,600 steps | **12.71** | **12.80** | 0.2455 |

Normalized WER drops by **47.7% relative** (24.46 → 12.80); raw WER by 73.9%.

| Step | 400 | 800 | 1200 | 1600 |
|---|---|---|---|---|
| WER raw | 13.25 | 13.48 | 13.01 | 12.71 |

Train loss fell from 0.24 to 0.07 while validation loss stayed flat around 0.245, so most of the gain came early and
further steps mostly fit the training set.

Caveats:
- The 500-clip eval set is the AMI `test` split and was also used to pick the best checkpoint (`load_best_model_at_end`),
  so the numbers are slightly optimistic. There is no separate held-out set. Treat them as indicative.
- Labels are lowercased, so the model outputs lowercase text. The raw gap versus the baseline is mostly style; the
  normalized numbers are the fair comparison.
- Training used 5 of 42 shards and 2 of 4 test shards, with a single run (no seeds or error bars).
- `ihm` is headset audio; far-field (`sdm`) will be worse.
- AMI numbers and FLEURS numbers use different data and are not comparable.

Model: [`saswattulo/whisper-small-ami`](https://huggingface.co/saswattulo/whisper-small-ami). Model card text: [docs/model_card_ami.md](docs/model_card_ami.md).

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

Run and monitor (this is how the AMI run above was launched):
```bash
./scripts/kaggle_push.sh                                   # push and start the run
kaggle kernels status saswattulo/whisper-small-ami         # queued / running / complete / error
kaggle kernels output saswattulo/whisper-small-ami -p ./kaggle_output   # download logs and outputs
```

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
