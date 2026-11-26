# 1. Small python image
FROM python:3.12-slim

WORKDIR /app

# 2. Install CPU-only PyTorch first ()
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install the other dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Download both models at build time, so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('intfloat/multilingual-e5-base'); \
CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"

# 5. Copy the code and the search index
COPY src/ src/
COPY data/index/ data/index/

# 6. Ollama runs on the host machine, not on this container
ENV OLLAMA_URL=http://host.docker.internal:11434/api/chat

EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]