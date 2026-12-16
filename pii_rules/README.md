# Правила уровня 1

Поиск ПДн и секретов в тексте без обучения. Значения с известным форматом находятся по форматам и контрольным суммам. Для паролей, CVV и PIN нужны подписи полей. Секреты ищутся по правилам gitleaks и по энтропии. ФИО и адреса находит Natasha. Затем найденное переводится в 51 класс заказчика:
- ФИО делится на фамилию, имя и отчество по морфологии (pymorphy3);
- адрес делится на индекс, регион, город, улицу и дом;
- паспорт делится на серию и номер.

Найденные фрагменты не пересекаются.

## Запуск

Папку `pii_rules` положить в корень пакета первого слоя, рядом с `layer1`.

```bash
pip install -r pii_rules/requirements.txt
```

```python
from pii_rules.greendata import find
find("Иванов Иван Петрович, тел. +7 999 111-22-33")
# [(0, 6, 'ФАМИЛИЯ'), (7, 11, 'ИМЯ'), (12, 20, 'ОТЧЕСТВО'), (27, 43, 'ТЕЛЕФОН')]
```

Предсказания для замера в формате JSONL:

```bash
python -m pii_rules.greendata --texts texts.jsonl --manifest manifest.csv --split val -o pred_level1_val.jsonl
python -m pii_rules.greendata --texts texts.jsonl --manifest manifest.csv --split test -o pred_level1_test.jsonl
```

Каскад из README первого слоя повторяется так:

```bash
python bench/combine.py --gold texts.jsonl --manifest manifest.csv --classes classes.csv \
  --regex reference=pred_reference_val.jsonl,pred_reference_test.jsonl \
  --regex level1=pred_level1_val.jsonl,pred_level1_test.jsonl \
  --gliner predictions_val.jsonl,predictions_test.jsonl -o combine.json
```

Справочник регулярок команды лежит в `detectors/regex_reference.py`. Весь каскад вживую считает `detectors/cascade.py`.

## Что даёт

На test датасета v2 (600 текстов):
- одни правила дают 0,404;
- каскад «справочник регулярок → правила уровня 1 → GLiNER» даёт 0,839.

Сильнее всего правила помогают на ИМЕНИ (0,89), ОТЧЕСТВЕ (0,92), СНИЛС, счёте и коде подразделения. Слабое место: ФАМИЛИЯ, точность 0,45. Слово из найденного ФИО, которое морфология не узнала как имя или отчество, считается фамилией. Здесь пригодится «Джефф».

Режим `mode="baseline"` оставлен для сравнения: только простые форматы, без контрольных сумм. По умолчанию работает `enhanced`.

Скорость на CPU для текстов датасета средней длины 835 знаков: медиана 16 мс, p95 33 мс. Загрузка Natasha при импорте занимает около 1,3 с. Процесс занимает около 240 МБ памяти.

## Лицензии

| Компонент | Лицензия |
|---|---|
| natasha, slovnet, navec, razdel, yargy | MIT |
| pymorphy2, pymorphy3 | MIT; словари из OpenCorpora, CC BY-SA 3.0 |
| Правила секретов (`detect/gitleaks_rules.py`) | взяты из gitleaks v8.30.1, MIT |
