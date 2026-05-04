FROM python:3.12-slim

WORKDIR /app

# System deps for faiss + sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py rag_engine.py ./

# HF Spaces serves on 7860
EXPOSE 7860
ENV STREAMLIT_SERVER_PORT=7860
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Cache models on HF Spaces persistent disk (/data/) so they survive restarts.
# First cold start downloads models once (~220MB); every restart after is instant.
ENV HF_HOME=/data/.hf_cache
ENV SENTENCE_TRANSFORMERS_HOME=/data/.hf_cache/sentence_transformers

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
