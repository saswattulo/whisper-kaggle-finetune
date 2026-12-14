# Whisper STT API: deploy kit

A small FastAPI service that serves your fine-tuned Whisper model with **faster-whisper** (CTranslate2, int8).
It runs on CPU with no GPU needed. Whisper small transcribes faster than real time on a 12-core laptop.

```
Kaggle notebook ──► saswattulo/whisper-small-en       (transformers weights)
                └─► saswattulo/whisper-small-en-ct2   (converted, used by this API)
```

## 1. Export the model (Kaggle, about 3 minutes)
Run the last cell of the notebook, **"Export for deployment"**. It converts the model, test-transcribes one clip,
and pushes `saswattulo/whisper-small-en-ct2` (private) to Hugging Face.

## 2. Run locally (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_TOKEN=hf_xxx                                  # Windows: set HF_TOKEN=hf_xxx   (repo is private)
uvicorn app:app --port 8000
```
Open http://localhost:8000/docs, then **POST /transcribe → Try it out**, upload a .wav/.mp3/.m4a, and click Execute.

Or use curl:
```bash
curl -F "file=@sample.wav" http://localhost:8000/transcribe
```
Response:
```json
{"text": "...", "segments": [{"start": 0.0, "end": 3.2, "text": "..."}],
 "audio_seconds": 3.2, "processing_seconds": 0.9}
```

## 3. Run with Docker
```bash
docker build -t whisper-stt .
docker run -p 8000:8000 -e HF_TOKEN=hf_xxx -v whisper-cache:/data/hf whisper-stt
```
The volume caches the model so restarts don't download it again.

## 4. Deploy publicly (free): Hugging Face Spaces
1. huggingface.co → New Space → SDK **Docker** → Blank. Choose the free CPU hardware.
2. Upload `app.py`, `requirements.txt` and `Dockerfile` to the Space.
3. Space Settings → **Variables and secrets**: add secret `HF_TOKEN`, and variable `PORT` = `7860`.
4. The Space builds and starts. Your API is at `https://<user>-<space>.hf.space/docs`.

The same image runs on any container host (Render, Railway, Fly.io, Google Cloud Run, a VM with Docker), with `HF_TOKEN` and `PORT` set.

## Settings (environment variables)
| Var | Default | Notes |
|---|---|---|
| `MODEL` | `saswattulo/whisper-small-en-ct2` | Hub repo or local folder |
| `DEVICE` | `auto` | `cpu` / `cuda` |
| `COMPUTE_TYPE` | `int8` | use `float16` on a GPU |
| `CPU_THREADS` | `0` (all) | |
| `LANGUAGE` | `en` | |
| `MAX_UPLOAD_MB` | `25` | |

## Notes
- This model was fine-tuned on FLEURS, so it writes **lowercase text without punctuation**. To get Whisper's normal
  cased, punctuated output, set `MODEL=Systran/faster-whisper-small` (the stock model, already converted).
  You can also use that to compare the two models on your own audio.
- `vad=true` (default) skips silence, which speeds up long recordings.
- For production you'd add an API key check, request logging, and a job queue for long files. Long recordings
  are better handled asynchronously than in a single HTTP request.
