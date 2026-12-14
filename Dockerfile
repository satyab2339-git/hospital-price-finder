# Hugging Face Spaces (Docker SDK, free CPU tier) or any container host. Serves on port 7860.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface PYTHONPATH=/app/src HPF_LIMIT_FILE=/tmp/hpf_usage.json

RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

# Download the embedding and reranking models at build time so startup is fast and offline.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY data/prices.parquet ./data/prices.parquet
COPY data/plans ./data/plans
# Chunk and embed the plan documents (bge-small) into data/index.
RUN python scripts/build_index.py && chown -R app:app /app

USER app
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "hpf.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
