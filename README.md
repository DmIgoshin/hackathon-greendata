# Датасет Практикум · GreenData v2

Синтетический датасет для детекции персональных данных в русскоязычных текстах, изображениях и PDF. Разметка содержит 51 класс заказчика и четыре класса расширенного слоя.

## Состав

| Слой | Всего | train | val | test |
| --- | --- | --- | --- | --- |
| Текст | 3000 | 1800 | 600 | 600 |
| PNG/JPEG | 500 | 300 | 100 | 100 |
| Страницы PDF | 80 | 48 | 16 | 16 |
| Всего | 3580 | 2148 | 716 | 716 |

В наборе 16 961 размеченных сущностей и 1 729 записей без сущностей.

## Архив данных

Архив размером 222 МБ содержит 3 540 файлов данных. В корне ZIP находятся `texts/`, `images/`, `pdf/` и `checksums_data.sha256`. [Файл выпуска на Google Drive](https://drive.google.com/file/d/1CDVfMYOEzT9JShG4idxEtsd1YFXKRrje/view?usp=sharing)

Разметка, манифест, отчёты, лицензия и контрольные суммы доступны в репозитории. Пути в манифесте и визуальной разметке указаны относительно каталога распаковки. Актуальную версию скачанного файла можно сверить по `checksums_archive.sha256`.

## Структура репозитория

```text
annotations/              Разметка текста, изображений и PDF
manifest.csv              Реестр документов и страниц
checksums_archive.sha256  SHA-256 архива
checksums_data.sha256     SHA-256 файлов данных
checksums.sha256          SHA-256 метаданных, отчётов и разметки
stats.md                  Статистика корпуса
audit.md                  Результаты проверок и ограничения
reports/                  Разрезы в CSV и диаграммы SVG
LICENSE                   Лицензии набора и источников
```

## Схема разметки

### Текст

```json
{"doc_id": "txt_example", "modality": "text", "subtype": "chat",
 "source": "own generator", "license": "CC0-1.0", "text": "Смирнова подтвердила заявку.",
 "group_id": "example/chat",
 "entities": [{"start": 0, "end": 8, "type": "ФАМИЛИЯ", "group": "человек",
               "fz": "Иные", "emit": "strict", "text": "Смирнова"}]}
```

Поле `emit` принимает `strict` или `extended`. В ответ заказчика по умолчанию попадают только `strict`. Расширенный слой это ЗДОРОВЬЕ, НАЦИОНАЛЬНОСТЬ, СУДИМОСТЬ и БИОМЕТРИЯ.

### Изображение

```json
{"doc_id": "img_scan_0001", "modality": "image", "subtype": "scan",
 "file": "images/scan/img_scan_0001.png", "width": 2480, "height": 3508,
 "dpi": 300, "page": 1, "source": "own renderer", "license": "CC0-1.0",
 "ocr_text": "…", "group_id": "document/anketa/0",
 "entities": [{"bbox": [660, 380, 1153, 415], "type": "ФАМИЛИЯ",
               "group": "человек", "fz": "Иные", "emit": "strict",
               "text": "Кузнецов"}]}
```

### PDF

```json
{"doc_id": "pdf_text_0001_p01", "pdf_id": "pdf_text_0001", "modality": "image",
 "subtype": "pdf", "pdf_kind": "pdf_text", "text_layer": "text",
 "file": "pdf/pdf_text_0001.pdf", "page": 1, "pages_total": 2,
 "width": 1240, "height": 1754, "dpi": 150, "ocr_text": "…",
 "group_id": "pdf/pdf_text/000",
 "entities": [{"bbox": [168, 205, 390, 229], "type": "ФАМИЛИЯ",
               "group": "человек", "fz": "Иные", "emit": "strict",
               "text": "Лебедева"}]}
```

Поле `pdf_kind` принимает `pdf_image`, `pdf_text`, `pdf_mixed` и `pdf_ocr`. Поле `text_layer` принимает `none`, `text` и `ocr`. Одна запись это одна страница, поле `pdf_id` связывает страницы одного файла. Для A4 при 150 dpi координаты 1240 на 1754.

### Конвенции

1. `start` включается, `end` нет, единица это символы Unicode. Срез текста от `start` до `end` равен полю `text`.
2. Текст не нормализуется.
3. Сущности в тексте не пересекаются и не вкладываются.
4. `bbox` это `[x1, y1, x2, y2]`, целые пиксели, начало координат в левом верхнем углу.
5. Для PDF координаты в пикселях страницы при 150 dpi.
6. Негатив это запись с пустым `entities`.
7. `manifest.csv` использует запятую как разделитель, поля с запятыми взяты в кавычки.

## Манифест

Колонки `manifest.csv` перечислены ниже.

`doc_id`, `pdf_id`, `modality`, `subtype`, `pdf_kind`, `text_layer`, `file`, `page`, `pages_total`, `n_entities`, `classes`, `source`, `license`, `split`.

Для текста и PNG поля PDF пустые. Для страницы PDF заполнены `pdf_id`, `pdf_kind`, `text_layer`, `page` и `pages_total`.

## Метрика

Заказчик рассчитывает качество класса как F1, умноженный на средний IoU. В итоговом результате текстовая компонента имеет вес 0,7, визуальная — 0,3.

## Проверка

Из корня репозитория выполните следующие команды.

```sh
shasum -a 256 -c checksums.sha256
shasum -a 256 -c checksums_archive.sha256
unzip -q dataset_v2.zip -d data
cmp checksums_data.sha256 data/checksums_data.sha256
(cd data && shasum -a 256 -c checksums_data.sha256)
```

## Отчёты и лицензии

Состав классов и сплитов, разнообразие форматов и размеры файлов описаны в [stats.md](stats.md). Проверки и ограничения собраны в [audit.md](audit.md). Лицензии источников перечислены в [LICENSE](LICENSE).
