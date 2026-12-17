# Решение в формате заказчика: python predict.py --input /data/input --output /data/output
# Сборка: docker build -t greendata-pii .
# Запуск как у заказчика (без сети, на CPU):
#   docker run --rm --network none -v "$PWD/input:/data/input:ro" -v "$PWD/output:/data/output" greendata-pii
# Отладка на своих файлах: docker run --rm -v "$PWD/data:/data" greendata-pii python pipeline.py /data/scan.png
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
# сеть при запуске закрыта (--network none): модели берутся только из кеша образа
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY . .
ENV OMP_THREAD_LIMIT=4
CMD ["python", "predict.py", "--input", "/data/input", "--output", "/data/output"]
