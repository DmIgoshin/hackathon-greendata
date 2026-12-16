# Сквозной пайплайн: python pipeline.py FILE [-o out.jsonl]
# Сборка: docker build -t greendata-pii .
# Запуск: docker run --rm -v "$PWD/data:/data" greendata-pii /data/scan.png -o /data/scan.jsonl
FROM python:3.11-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY layer1/requirements.txt layer1/requirements.txt
COPY pii_rules/requirements.txt pii_rules/requirements.txt
COPY detectors/requirements.txt detectors/requirements.txt
COPY requirements-dev.txt ./
# torch для CPU: без видеокарты так образ меньше на несколько гигабайт
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-dev.txt
# базовая модель GLiNER (1,15 ГБ) попадает в образ, чтобы сервис не качал её при старте
ARG WITH_MODEL=1
RUN if [ "$WITH_MODEL" = "1" ]; then python -c "from huggingface_hub import snapshot_download; snapshot_download('metrika-labs/ru-pii-ner-gliner2.5')"; fi
COPY . .
ENV OMP_THREAD_LIMIT=4
ENTRYPOINT ["python", "pipeline.py"]
