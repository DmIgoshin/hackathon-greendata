# Сторонние компоненты и уведомления

Этот файл перечисляет сторонние компоненты, которые использует итоговый пайплайн, их лицензии и атрибуцию. Полные тексты лицензий лежат в каталоге `licenses/`. Ссылки на эти тексты приводятся ниже, чтобы условия были доступны без обращения к внешним ресурсам.

## Правила секретов gitleaks

Файл `pii_rules/detect/gitleaks_rules.py` сгенерирован из конфигурации по умолчанию gitleaks v8.30.1. Исходная конфигурация `config/gitleaks.toml` имеет контрольную сумму `e163e53b9e7e8a8511e77271e2b323ed057759542a6d988258afe3a1fa329caf`. Правила переработаны из формата TOML в структуры Python, поэтому файл является производной работой.

- Проект, [gitleaks](https://github.com/gitleaks/gitleaks)
- Автор, Zachary Rice
- Лицензия, MIT, полный текст в [licenses/MIT.txt](licenses/MIT.txt), copyright в [licenses/NOTICE-gitleaks.txt](licenses/NOTICE-gitleaks.txt)

## Модель и адаптер

Базовая модель `metrika-labs/ru-pii-ner-gliner2.5` загружается с Hugging Face по Apache-2.0. Зафиксированная ревизия `ad67c44bdf55ed493b7a341ff283e72d8af34349`. LoRA-адаптер в каталоге `adapter/` создан командой GreenData и ссылается на эту базовую модель.

- Базовая модель, [metrika-labs/ru-pii-ner-gliner2.5](https://huggingface.co/metrika-labs/ru-pii-ner-gliner2.5)
- Лицензия, Apache-2.0, полный текст в [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)
- Атрибуция, [licenses/NOTICE-model.txt](licenses/NOTICE-model.txt)

Библиотека GLiNER2 распространяется по Apache-2.0.

- Проект, [EmergentMethods/GLiNER2](https://github.com/EmergentMethods/GLiNER2)
- Лицензия, Apache-2.0, полный текст в [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)

## Словари OpenCorpora

Морфологические словари, которые использует `pymorphy3`, собраны из корпуса [OpenCorpora](https://opencorpora.org/). Они распространяются по CC BY-SA 3.0 и используются без изменений.

- Источник данных, [OpenCorpora](https://opencorpora.org/)
- Лицензия, CC BY-SA 3.0, полный текст в [licenses/CC-BY-SA-3.0.txt](licenses/CC-BY-SA-3.0.txt)

## Данные dataset_v2

Собственные записи набора распространяются по CC0 1.0. Записи из открытых источников сохраняют лицензии этих источников. Полный текст CC0 1.0 лежит в [licenses/CC0-1.0.txt](licenses/CC0-1.0.txt). Состав источников и их лицензии перечислены в [dataset_v2/LICENSE](dataset_v2/LICENSE), атрибуция сторонних записей в [licenses/NOTICE-dataset-v2.txt](licenses/NOTICE-dataset-v2.txt).

## Компоненты OCR и чтения PDF

- Tesseract OCR и языковые пакеты `rus`, `eng`, Apache-2.0, полный текст в [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)
- pypdfium2 и PDFium, Apache-2.0 и BSD-3-Clause

## Python-пакеты

Перечисленные ниже пакеты используются как зависимости и распространяются по своим лицензиям. Их исходный код не изменялся.

| Пакет | Лицензия |
|---|---|
| torch | BSD-3-Clause, Apache-2.0 и лицензии встроенных компонентов |
| gliner2 | Apache-2.0 |
| peft, transformers, tokenizers, sentencepiece, safetensors, huggingface-hub, accelerate | Apache-2.0 |
| natasha, slovnet, navec, razdel, yargy | MIT |
| pymorphy2, pymorphy3 | MIT |
| numpy | BSD-3-Clause |
| Pillow | MIT-CMU |
| pandas, pyarrow, psutil | BSD-3-Clause и Apache-2.0 |

Полные тексты MIT и Apache-2.0 лежат в [licenses/MIT.txt](licenses/MIT.txt) и [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

## Словарь mention_lexicon

Словарь `detectors/mention_lexicon.json` собран из общероссийских классификаторов и ГАР. Основания использования и атрибуция перечислены в [docs/Источники_и_атрибуция.md](docs/Источники_и_атрибуция.md).
