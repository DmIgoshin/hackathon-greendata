FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=4

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-lock.txt ./

# torch 2.14.1 с CUDA 12.6 под GeForce RTX 4090.
# С --gpus all GLiNER идёт на видеокарту. Без неё тот же пакет считает на CPU.
RUN python -c "from pathlib import Path; src=Path('requirements-lock.txt'); lines=[ln for ln in src.read_text(encoding='utf-8').splitlines(True) if not ln.startswith('torch==')]; Path('requirements-no-torch.txt').write_text(''.join(lines), encoding='utf-8')" \
 && pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir --no-deps -r requirements-no-torch.txt \
 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 \
 && pip install --no-cache-dir --no-deps --force-reinstall -r requirements-no-torch.txt \
 && rm -f requirements-no-torch.txt \
 && python -c "import torch; cuda=torch.backends.cuda.is_built(); print(torch.__version__, 'cuda_built', cuda); raise SystemExit(0 if cuda else 'в образ попал torch без CUDA')"

COPY prefetch_model.py ./
RUN python prefetch_model.py
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

COPY predict.py customer_classes.py check_output.py ./
COPY adapter ./adapter
COPY detectors ./detectors
COPY layer1 ./layer1
COPY pii_rules ./pii_rules
COPY THIRD_PARTY_NOTICES.md ./THIRD_PARTY_NOTICES.md
COPY licenses ./licenses

CMD ["python", "predict.py", "--input", "/data/input", "--output", "/data/output"]
