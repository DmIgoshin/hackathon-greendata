# Русский адаптер Jeff для проверки кандидатов NER

Актуальные результаты полного эксперимента и вывод по Jeff лежат в [REPORT.md](REPORT.md). Состояние работ на 17.12.2026 лежит в [STATE.md](STATE.md). Основные разделы ниже описывают пилот и ручные команды для Colab, итог приведен в конце.

T4 в Colab подходит. Это LoRA-адаптер к базе 0.8B. Полное дообучение на T4 не поместится. 16 ГБ видеопамяти хватает, если не ставить длину 8192 и не поднимать batch. Один проход по нашему набору займет ориентировочно от часа до трех. Чекпоинты лучше писать сразу в Google Drive.

Первый набор строк собран без кандидатов NER. В нем золотые сущности, подмена типа, случайные фрагменты и тексты без сущностей. Финальные строки по кандидатам GLiNER собраны в `runs/full_pipeline/data`, их устройство описано в [REPORT.md](REPORT.md).

## Готовые файлы

| Файл | Содержание |
|---|---|
| `build_rows.py` | сборка строк из `dataset_v2` |
| `filter_leaks.py` | удаление из train строк, найденных leak-check |
| `README.md` | эта инструкция |
| `jeff_colab.ipynb` | ноутбук Colab для пилота, обучения и оценки |
| `data/rows_train.jsonl` | 20 805 строк для обучения до фильтра |
| `data/rows_dev.jsonl` | 2 680 строк для выбора чекпоинта |
| `data/rows_val.jsonl` | 7 706 строк для калибровки |
| `data/rows_test.jsonl` | 7 790 строк для финальной оценки |
| `data/pilot.jsonl` | 200 сбалансированных строк для проверки базы |
| `data/stats.json` | счетчики строк |

В наборе 16 836 положительных строк и 22 145 отрицательных. Все 55 классов присутствуют в train, val и test. Сплиты взяты из манифеста v2. Train и dev разделены по `group_id`, поэтому один шаблон не попадает в оба файла. Финальный замер отбрасывает четыре расширенных класса и работает с 51 классом заказчика.

## Данные

Первая версия строк собрана без NER. Положительные строки дают золотые сущности. Отрицательные строки дают подмену типа, случайные фрагменты из текстов с сущностями и фрагменты из текстов без сущностей. Класс в вопросе намеренно ставится неверным, чтобы модель училась проверять тип.

`state` содержит три поля. В `text` лежит окно с кандидатом, выделенным `[[...]]`. В `candidate` лежит сам фрагмент. В `entity_type` лежит русский код класса и английское описание, например `ТЕЛЕФОН (phone number)`. База Jeff английская, поэтому описание на английском важно на первом этапе. Инструкция и критерии yes/no на английском.

Для изображений и PDF берется `ocr_text`. Смещения сущностей ищутся по тексту сущности. Если фрагмент не найден, строка пропускается. Сейчас пропущено 0 документов, но реальные ошибки Docling могут отличаться. После готовности первого слоя стоит добавить несколько реальных OCR-выходов и проверить адаптер на них отдельно.

Финальные строки добавляют кандидатов NER. Они собраны в `runs/full_pipeline/data` по предсказаниям GLiNER, скрипт `build_jeff_rows_full.py` собирает их для текста, изображений и PDF.

## Colab на T4

Открой Colab, выбери среду с GPU T4 и проверь версию Python.

```python
!nvidia-smi
!python --version
```

Для v1.2 нужен Python 3.12 или новее. Если в Colab 3.11, поставь 3.12 через `uv`.

```bash
!pip install uv
!uv python install 3.12
!uv venv --python 3.12
```

### Установка

```bash
!git clone https://github.com/firelex/jeff.git
%cd jeff
!git checkout v1.2
!uv sync --extra lora
```

`--extra cuda` можно добавить, если быстрые ядра Qwen3.5 ставятся на T4. T4 это Turing, и часть быстрых ядер может не поддерживаться. Если установка с `cuda` падает или обучение не стартует, оставь только `--extra lora`. Стандартный путь медленнее, но рабочий.

База занимает около 1.7 ГБ. Скачай ее заранее.

```bash
!uv run hf download mstrasser/Jeff-Qwen3.5-0.8B --revision v1.2 --local-dir /content/Jeff-Qwen3.5-0.8B-v1.2
```

Строки из `data/` загрузи в Colab или на Google Drive. Пути ниже предполагают, что они лежат в `/content/data`.

### Проверки

Команды ниже относятся к пилотным строкам. Финальные строки по кандидатам NER проверены в `full_pipeline_2_jeff.ipynb`.

```bash
!uv run jeff-kit check-rows /content/data/rows_train.jsonl
!uv run jeff-kit check-rows /content/data/rows_val.jsonl
!uv run jeff-kit check-rows /content/data/rows_dev.jsonl
!uv run jeff-kit check-rows /content/data/rows_test.jsonl
!uv run jeff-kit check-rows /content/data/pilot.jsonl
!uv run jeff-kit leak-check --report /content/runs/leaks.json \
  --train /content/data/rows_train.jsonl \
  --against /content/data/rows_dev.jsonl /content/data/rows_val.jsonl /content/data/rows_test.jsonl
```

Первый `leak-check` по нашему набору падает. Пересекаются строки `negative_text`, потому что негативные тексты в v2 близки друг к другу, и разбиение по `group_id` не ловит эти near-копии. Убирать пересекающиеся строки из train нужно по отчету. Флаг `--report` пишет все `train_id`. Дальше `filter_leaks.py` убирает их из train. Dev, val и test не меняются.

```bash
!uv run python "/content/drive/MyDrive/Джефф/filter_leaks.py" \
  --rows /content/data/rows_train.jsonl \
  --report /content/runs/leaks.json \
  --out /content/data/rows_train_clean.jsonl
```

После фильтра проверь clean-файл и снова запусти `leak-check`.

```bash
!uv run jeff-kit check-rows /content/data/rows_train_clean.jsonl
!uv run jeff-kit leak-check --train /content/data/rows_train_clean.jsonl \
  --against /content/data/rows_dev.jsonl /content/data/rows_val.jsonl /content/data/rows_test.jsonl
!uv run jeff-kit shortcut-report --train /content/data/rows_train_clean.jsonl \
  --test /content/data/rows_val.jsonl \
  --out /content/runs/shortcuts.md \
  --text-field text \
  --class-field source.candidate_source
```

`shortcut-report` может отметить перекос меток и признаки длины. Флаг по `source.candidate_source` ожидаем, это источник метки, а не поле, которое видит модель. Флаг по поверхностным признакам тоже ожидаем. Отрицательные `negative_text` собраны из текстов без сущностей, их стиль отличается. Модель может выучить стиль документа. Для NER-кандидатов этот перекос исчезнет. Сообщения про `email` и `phone` это не утечка, а сама задача, данные синтетические PII.

### Пилот

Перед обучением прогони базу на 200 строках пилота. Это даст ответ, есть ли у базы хоть какой-то сигнал на русском. Строки сбалансированы, по 100 yes и no.

```bash
!uv run jeff-evaluate --local \
  --checkpoint /content/Jeff-Qwen3.5-0.8B-v1.2 \
  --data /content/data/pilot.jsonl \
  --output /content/runs/pilot.json
```

Флаг `--local` обязателен. Флаги `--test`, `--base` и `--out` относятся к `jeff-kit evaluate`, а не к `jeff-evaluate`. `jeff-kit evaluate` требует адаптер, поэтому для проверки одной базы он не подходит.

`jeff-evaluate` покажет accuracy и калибровочную ошибку. Для AUC нужен отдельный расчет по вероятностям. На сбалансированном пилоте accuracy 0.5 означает отсутствие сигнала. Это не приговор для адаптера, официальные адаптеры тоже сильно прибавляют относительно базы. Но если и адаптер не даст прироста над NER, Jeff в этой роли не нужен.

### Обучение

Перед запуском проверь флаги командой `uv run jeff-train --help`. Пример ниже рассчитан на T4, короткие окна и один проход.

```bash
!uv run jeff-train \
  --train /content/data/rows_train_clean.jsonl \
  --development /content/data/rows_dev.jsonl \
  --temperature /content/data/rows_val.jsonl \
  --run /content/drive/MyDrive/Джефф/runs/pii_verifier \
  --output /content/drive/MyDrive/Джефф/checkpoints/pii_verifier \
  --base-model mstrasser/Jeff-Qwen3.5-0.8B \
  --revision v1.2 \
  --lora-rank 16 \
  --lr 2e-4 \
  --readout-lr 5e-6 \
  --epochs 1 \
  --seed 42 \
  --batch-size 8 \
  --effective-batch-size 64 \
  --token-budget 1024 \
  --max-length 1024 \
  --eval-every 200 \
  --resume-every 100
```

Строки короткие, поэтому 1024 токенов достаточно. Длина 8192 на T4 почти наверняка даст OOM. Если OOM появится и здесь, уменьши `--batch-size` до 4 и `--max-length` до 512. Ранг `--lora-rank 16` на первом прогоне не меняй.

Чекпоинты пишутся в Drive, чтобы пережить обрыв Colab. Если сессия оборвалась, запусти команду снова с тем же `--output`. Перед долгим прогоном сделай короткий тест на 500 строках, чтобы проверить скорость и память. Для этого можно взять первые 500 строк `rows_train.jsonl` и `rows_dev.jsonl`.

### Оценка

Для быстрой проверки адаптера на test.

```bash
!uv run jeff-evaluate --local \
  --checkpoint /content/drive/MyDrive/Джефф/checkpoints/pii_verifier \
  --data /content/data/rows_test.jsonl \
  --output /content/runs/eval.json
```

Флаг `--local` обязателен. `--checkpoint` указывает на папку адаптера. `--calibration` к этой команде не относится, он нужен только для сырой базы без чекпоинта.

В v1.2 `jeff-kit evaluate` требует для `--adapter` объединенный чекпоинт. Прямой `jeff-evaluate` может принять папку LoRA через `--checkpoint`. Если папка не загружается, используй `jeff-kit evaluate` с объединенным чекпоинтом или текущую ветку Jeff. Для финальной оценки нужны три варианта. Сырая Qwen3.5-0.8B, Jeff без адаптера и Jeff с адаптером. Ориентироваться нужно на итоговую метрику заказчика в связке с NER. Accuracy классификатора сама по себе мало что говорит.

## Ограничения T4

- T4 подходит для LoRA. Полное дообучение 0.8B на нем не поместится. Всегда используй `--lora-rank`.
- Длина 8192 и batch 32 не нужны. Наши окна короткие. `--max-length 1024` и `--batch-size 8` стартовые значения.
- Быстрые ядра могут не работать на T4. Если `--extra cuda` ломает установку или запуск, работай без него.
- Бесплатный Colab может оборвать сессию. Пиши `--output` и `--run` в Drive и используй `--resume-every`.
- Один проход по этому набору ориентировочно занимает от часа до трех. Это оценка. Замером она не подтверждена. Сначала сделай короткий прогон на 500 строках.
- Адаптер v1.2 не загрузится на базу v1.4. Если переходишь на v1.4, нужен отдельный прогон и другой Python.

## Версии

База зафиксирована на v1.2. Для нее нужен Python 3.12, что удобно для Colab, и весь набор инструментов есть в теге `v1.2`. v1.2 уже устарела, но для хакатона это рабочий вариант. Финальный адаптер тоже на v1.2.

Текущая база на 15.12 это v1.4, `mstrasser/jeff-base`. Она требует Python 3.13 и текущую ветку Jeff. Адаптер между версиями не переносится. Строки можно использовать заново. Переход на v1.4 имеет смысл, только если на него остается время и нужен свежий бейзлайн.

Код Jeff под MIT, веса и база под Apache 2.0. В финальный Docker нужно положить лицензии Qwen и Jeff. Внешний API для обучения не нужен. Модель скачивается из Hugging Face на этапе подготовки, а запуск решения идет без сети.

## Результат

Полный эксперимент описан в [REPORT.md](REPORT.md). Адаптер при пороге 0.3 дает на test Score 0.8024 против 0.8013 без Jeff. Прирост 0.0011 не проходит порог заказчика 95 процентов в парном бутстрэпе, а фильтрация почти не меняет F1 строк. Jeff не включается в финальную сборку.

## Ссылки

- [Репозиторий Jeff](https://github.com/firelex/jeff)
- [Тег v1.2](https://github.com/firelex/jeff/tree/v1.2)
- [Adapter kit](https://github.com/firelex/jeff/tree/v1.2/examples/adapter-kit)
- [Карточка Jeff-Qwen3.5-0.8B v1.2](https://huggingface.co/jeff-legacy/Jeff-Qwen3.5-0.8B)
- [Текущая база v1.4](https://huggingface.co/mstrasser/jeff-base)
- [База Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
