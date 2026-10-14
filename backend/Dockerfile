FROM python:3.10-slim

WORKDIR /app
# CPU build of torch: the default Linux wheel bundles CUDA, gigabytes this image never
# uses (the LLM and Whisper run on the lab GPU API; torch here serves MiniLM and the
# local Whisper fallback)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# models, caches and run folders live on volumes, so rebuilding the image keeps them
ENV MODELS_DIR=/data/models CACHE_DIR=/data/cache RUNS_DIR=/data/runs
EXPOSE 8000
CMD ["uvicorn", "modules.platform.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
