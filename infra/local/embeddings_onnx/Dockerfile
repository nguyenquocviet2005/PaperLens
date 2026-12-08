FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ARG MODEL_ID=BAAI/bge-small-en-v1.5
ENV MODEL_ID=${MODEL_ID} MODEL_DIR=/models HF_HOME=/tmp/hf
COPY build_model.py server.py ./
RUN python build_model.py && rm -rf /tmp/hf
EXPOSE 80
HEALTHCHECK --interval=10s --retries=30 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "80"]
