"""Скачать зафиксированную ревизию базовой модели GLiNER в кеш образа при сборке Docker."""
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = 'metrika-labs/ru-pii-ner-gliner2.5'
REVISION = 'ad67c44bdf55ed493b7a341ff283e72d8af34349'


if __name__ == '__main__':
    snapshot_path = Path(snapshot_download(MODEL, revision=REVISION))
    if snapshot_path.name != REVISION:
        raise SystemExit(f'снимок {snapshot_path.name} не равен ревизии {REVISION}')
    refs_dir = snapshot_path.parent.parent / 'refs'
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / 'main').write_text(REVISION)
    print(MODEL)
