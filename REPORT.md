# Эксперимент Jeff. Проверка кандидатов NER в полном каскаде

Эксперимент проверял, повышает ли Jeff итоговый Score каскада на test. Адаптер Jeff обучен на кандидатах GLiNER для текста, изображений и PDF. При пороге 0.3 на test Score равен 0.8024 против 0.8013 без Jeff. Парный бутстрэп по документам показывает победу адаптера в 91.0 процента повторов, это ниже порога заказчика 95 процентов. Прирост не считается устойчивым, Jeff не включается в финальную сборку.

## Условия эксперимента

Набор `dataset_v2` содержит 3000 текстов и 580 страниц изображений и PDF. Разметка лежит в `dataset_v2/annotations/texts.jsonl` и `dataset_v2/annotations/images.jsonl`. Сплиты взяты из `data-generator/data/dataset_v2/manifest.csv`. В работе 51 класс заказчика, четыре расширенных класса отброшены.

Строки Jeff собраны по кандидатам GLiNER. Для текста метка `yes` ставится при точном совпадении класса и границ. Для изображений и PDF метка `yes` ставится при IoU не ниже 0.5 с эталонной рамкой того же класса. В train 6183 строки, в dev 793, в val 2264, в test 2294.

Каскад состоит из регулярок, правил уровня 1 и GLiNER. Для изображений и PDF текст получает первый слой с Tesseract и текстовым слоем PDF. Jeff получает кандидата, тип и локальное окно и возвращает вероятность `yes`.

База Jeff-Qwen3.5-0.8B v1.2. Адаптер LoRA обучен на train по кандидатам всех модальностей. Полный конфиг лежит в `runs/full_pipeline/train_runs/full_pipeline_jeff/config.json`. Порог 0.3 выбран на val по Score для обоих вариантов.

## Метрики каскада

| Вариант | Split | Q_text | Q_img | Score |
|---|---|---|---|---|
| Без Jeff | val | 0.8528 | 0.6474 | 0.7912 |
| Без Jeff | test | 0.8435 | 0.7029 | 0.8013 |
| Jeff без адаптера | val | 0.8521 | 0.6521 | 0.7921 |
| Jeff без адаптера | test | 0.8424 | 0.7051 | 0.8012 |
| Jeff с адаптером | val | 0.8530 | 0.6496 | 0.7920 |
| Jeff с адаптером | test | 0.8430 | 0.7076 | 0.8024 |

На test база без адаптера дает 0.8012, адаптер 0.8024. Прирост адаптера 0.0011 получен за счет Q_img, которая выросла с 0.7029 до 0.7076. Q_text снизилась с 0.8435 до 0.8430. На val Score вырос с 0.7912 до 0.7920.

Порог 0.3 на test остается лучшим для адаптера. Для базы лучший порог на test равен 0.2, он дает Score 0.8022. Выбор порога на val для базы не переносится. Полный скан порогов на val и test лежит в `runs/full_pipeline/metrics/full_pipeline_jeff.json`.

## Фильтрация строк

При приеме всех кандидатов F1 строк равен 0.8839 на val и 0.8826 на test. База Jeff при пороге 0.3 дает 0.8807 и 0.8805, адаптер дает 0.8838 и 0.8835. Фильтрация почти не меняет F1 строк, а база уступает приему всех кандидатов.

На test адаптер отклоняет 29 кандидатов из 2294. В тексте это 17 строк, среди них 10 верных и 7 ложных. На изображениях это 12 строк, среди них 1 верная и 11 ложных. На val отклоняется также 29 строк из 2264, в тексте 10 верных из 17, на изображениях 3 верных из 12. Q_img растет за счет единичных отказов от ложных рамок, Q_text теряет верные сущности.

Accuracy Jeff на строках у адаптера 0.7566 на val и 0.7524 на test, у базы та же. Калибровочная ошибка ECE снизилась с 0.0770 до 0.0490 на val и с 0.0714 до 0.0510 на test. Адаптер меняет распределение вероятностей, но не точность классификации.

## Устойчивость прироста

Парный бутстрэп по документам на test, 10 000 повторов, seed 42, дает победу адаптера над каскадом без Jeff в 91.0 процента повторов. Разница Score лежит в интервале от -0.0005 до +0.0028. Правило заказчика требует долю не ниже 95 процентов, иначе качество считается сопоставимым. Результат записан в `runs/full_pipeline/metrics/jeff_bootstrap.json`.

Отдельно проверен вариант только для изображений. При пороге 0.3 он дает долю побед 99.57 процента и Score 0.8027. Но порог 0.3 выбран на val для общего варианта. Порог, выбранный на val по изображениям, равен 0.35, и на test доля побед падает до 66.9 процента, Score равен 0.8020. Вариант требует отдельной проверки и не служит основанием для включения Jeff.

## Вывод

Jeff не включается в финальную сборку. Полный вариант дает прирост Score 0.0011, который не проходит порог 95 процентов. Фильтрация не улучшает F1 строк. Вариант только для изображений опирается на порог, выбранный не по val для этого варианта.

Финальная сборка использует Tesseract, `pii_rules` и GLiNER. Решение по Jeff и открытые вопросы записаны в `STATE.md`.

## Воспроизведение

Команды выполняются из корня ветки. Каталогов `dataset_v2` и `data-generator` в ветке нет, их путь задается в `PROJECT_DIR`. Для `bootstrap_jeff_gain.py` нужен numpy.

```bash
PROJECT_DIR=/path/to/Практикум
python3 score_full_pipeline.py \
  --texts "$PROJECT_DIR/dataset_v2/annotations/texts.jsonl" \
  --images "$PROJECT_DIR/dataset_v2/annotations/images.jsonl" \
  --manifest "$PROJECT_DIR/data-generator/data/dataset_v2/manifest.csv" \
  --classes "$PROJECT_DIR/data-generator/data/dataset_v2/reports/classes.csv" \
  --work-dir runs/full_pipeline \
  --splits val test \
  --eval-dir runs/full_pipeline/eval/full_pipeline_jeff \
  --variants base adapter \
  --out runs/full_pipeline/metrics/full_pipeline_jeff.json
```

```bash
PROJECT_DIR=/path/to/Практикум
python3 bootstrap_jeff_gain.py \
  --texts "$PROJECT_DIR/dataset_v2/annotations/texts.jsonl" \
  --images "$PROJECT_DIR/dataset_v2/annotations/images.jsonl" \
  --manifest "$PROJECT_DIR/data-generator/data/dataset_v2/manifest.csv" \
  --classes "$PROJECT_DIR/data-generator/data/dataset_v2/reports/classes.csv" \
  --work-dir runs/full_pipeline \
  --eval-dir runs/full_pipeline/eval/full_pipeline_jeff \
  --split test \
  --variant adapter \
  --threshold 0.3 \
  --apply-to all \
  --replicates 10000 \
  --seed 42 \
  --out runs/full_pipeline/metrics/jeff_bootstrap.json
```

Для варианта только с изображениями используются те же параметры с `--apply-to image` и `--threshold 0.3` или `0.35`.

## Артефакты

| Путь | Содержание |
|---|---|
| `full_pipeline_1_predictions.ipynb` | предсказания каскада и строки Jeff |
| `full_pipeline_2_jeff.ipynb` | обучение, оценка Jeff и метрики каскада |
| `runs/full_pipeline/ner_text` | кандидаты регулярок, правил и GLiNER для текста |
| `runs/full_pipeline/ner_image` | кандидаты и текст страниц для изображений и PDF |
| `runs/full_pipeline/data` | строки Jeff для train, dev, val и test |
| `runs/full_pipeline/eval/full_pipeline_jeff` | вероятности Jeff, отчеты и манифесты |
| `runs/full_pipeline/metrics` | базовые метрики, метрики каскада и бутстрэп |
| `runs/full_pipeline/train_runs/full_pipeline_jeff` | конфиг, события и оценки обучения |
| `runs/full_pipeline/checkpoints/full_pipeline_jeff` | адаптер Jeff и метаданные чекпоинта |

## Ограничения

Jeff фильтрует кандидатов и не восстанавливает пропуски NER. Порог выбран на val, test использован для проверки результата. Вывод относится к 51 классу заказчика и текущей разметке `dataset_v2`. База Jeff v1.2 устарела, переход на v1.4 требует нового адаптера и нового замера.
