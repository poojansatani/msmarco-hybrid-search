# Hugging Face Space (Docker SDK, free CPU tier).
# Debian trixie has OpenJDK 21, which Pyserini's Lucene (Anserini) needs.
FROM python:3.12-slim-trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-21-jdk-headless curl && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch first, so Pyserini does not pull the 3 GB CUDA build.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake the two Lucene indexes (~4.4 GB) and the models into the image, so a
# cold start does not download them again.
RUN python -c "from pyserini.util import download_prebuilt_index as d; d('msmarco-v1-passage'); d('msmarco-v1-passage.splade-pp-ed')" && \
    python -c "from transformers import AutoModel, AutoTokenizer as T; \
[(T.from_pretrained(m), AutoModel.from_pretrained(m)) for m in ('naver/splade-cocondenser-ensembledistil', 'cross-encoder/ms-marco-MiniLM-L-12-v2')]"

COPY --chown=user . .
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
