FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HOME=/data/hf PORT=8000
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
# Optional: bake the model into the image instead of downloading at start-up
# COPY model /app/model
# ENV MODEL=/app/model
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
