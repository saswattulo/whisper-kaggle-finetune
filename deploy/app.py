"""Speech-to-text API for the fine-tuned Whisper model (faster-whisper / CTranslate2)."""
import os, tempfile, time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from faster_whisper import WhisperModel

MODEL = os.getenv("MODEL", "saswattulo/whisper-small-en-ct2")  # Hub repo id or local folder
DEVICE = os.getenv("DEVICE", "auto")                # "cpu", "cuda" or "auto"
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")    # int8 on CPU; "float16" on GPU
CPU_THREADS = int(os.getenv("CPU_THREADS", "0"))    # 0 = all cores
LANGUAGE = os.getenv("LANGUAGE", "en")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    # HF_TOKEN in the environment is picked up automatically for private repos
    state["model"] = WhisperModel(MODEL, device=DEVICE, compute_type=COMPUTE_TYPE, cpu_threads=CPU_THREADS)
    print(f"Loaded {MODEL} ({DEVICE}, {COMPUTE_TYPE}) in {time.time() - t:.1f}s", flush=True)
    yield
    state.clear()

app = FastAPI(title="Whisper STT", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "loading", "model": MODEL}

@app.post("/transcribe")
def transcribe(file: UploadFile = File(...), beam_size: int = 5, vad: bool = True):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(data); tmp.flush()
        t = time.time()
        try:
            segments, info = state["model"].transcribe(tmp.name, language=LANGUAGE, task="transcribe",
                                                       beam_size=beam_size, vad_filter=vad)
            segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
        except Exception as e:  # unreadable / unsupported audio
            raise HTTPException(422, f"Could not transcribe audio: {e}")
    return {
        "text": " ".join(s["text"] for s in segs),
        "segments": segs,
        "audio_seconds": round(info.duration, 2),
        "processing_seconds": round(time.time() - t, 2),
    }
