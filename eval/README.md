# Инструменты оценки

Все команды выполняются из корня репозитория после установки `requirements.txt` и `eval/requirements.txt`.

## Состав

| Файл | Назначение |
|---|---|
| `metric.py` | Метрика заказчика. Считает `Q_text`, `Q_img`, `Score`, per-class метрики, micro и macro F1, средний IoU |
| `test_metric.py` | Проверки метрики на примере из документа заказчика |
| `fix_labels.py` | Исправляет сдвиг 39 сущностей в публичных метках заказчика |
| `prepare_dataset.py` | Создает вход и метки `test` из `dataset_v2` |
| `prepare_pii_bench.py` | Готовит текстовый вход PII-Bench из локальных parquet-файлов |
| `eval_pii_bench.py` | Считает адаптированные метрики PII-Bench по 12 типам |
| `measure_speed.py` | Измеряет задержку по документам и страницам, пиковую память и CPU-время |
| `baseline_predict.py` | Бейзлайн заказчика для сравнения качества |

## Публичный пример

Публичный пример заказчика и его метки в репозиторий не входят. Возьмите вход и метки из пакета заказчика, положите их в `evaluation/public_demo/input` и `evaluation/public_demo/labels_source`. Исправление меток и расчет выполняется так.

```bash
python eval/fix_labels.py \
  --input evaluation/public_demo/input \
  --labels evaluation/public_demo/labels_source \
  --out evaluation/public_demo/labels
cp evaluation/public_demo/labels_source/imgs_labels.jsonl \
  evaluation/public_demo/labels/imgs_labels.jsonl

python eval/metric.py \
  --input evaluation/public_demo/input \
  --pred evaluation/public_demo/predictions \
  --labels evaluation/public_demo/labels \
  --json evaluation/public_demo/metrics.json \
  --md evaluation/public_demo/metrics.md
```

## dataset_v2 test

Файлы `dataset_v2` скачиваются отдельно, ссылки приведены в основном README. Готовые метки лежат в `evaluation/dataset_v2_test/labels/`. Вход и метки заново собираются командой `eval/prepare_dataset.py`.

```bash
python eval/prepare_dataset.py --out /tmp/greendata_dataset_v2_test
python predict.py \
  --input /tmp/greendata_dataset_v2_test/input \
  --output /tmp/greendata_dataset_v2_pred
python eval/metric.py \
  --input /tmp/greendata_dataset_v2_test/input \
  --pred /tmp/greendata_dataset_v2_pred \
  --labels /tmp/greendata_dataset_v2_test/labels \
  --json /tmp/greendata_dataset_v2_metrics.json \
  --md /tmp/greendata_dataset_v2_metrics.md
```

## PII-Bench

Нужны локальные `pii_entity.parquet` и `pii_domain.parquet`. Тексты PII-Bench в репозиторий не входят.

```bash
python eval/prepare_pii_bench.py \
  --entity-parquet /path/to/pii_entity.parquet \
  --domain-parquet /path/to/pii_domain.parquet \
  --out /tmp/pii_bench_input
python predict.py --input /tmp/pii_bench_input --output /tmp/pii_bench_pred
python eval/eval_pii_bench.py \
  --pred /tmp/pii_bench_pred/text_pred.jsonl \
  --entity-parquet /path/to/pii_entity.parquet \
  --domain-parquet /path/to/pii_domain.parquet \
  --out /tmp/pii_bench_metrics.json \
  --md /tmp/pii_bench_metrics.md
```

## Задержка и ресурсы

```bash
python eval/measure_speed.py \
  --input /tmp/greendata_dataset_v2_test/input \
  --output /tmp/greendata_speed_pred \
  --result /tmp/greendata_speed_timing.json
```

Скрипт повторяет основной запуск и сохраняет распределение задержек, пиковую память и CPU-время. Модель загружается один раз перед началом измерения. Время загрузки записано отдельно.

## Проверка инструментов

```bash
pytest -q tests
python -m unittest discover -s eval -p 'test_metric.py' -v
```
