# PII-Bench

PII-Bench это независимый текстовый набор для проверки персональных данных. Локальная копия содержит 1810 записей из сплитов `entity` и `domain`. Тексты и предсказания сюда не включены из-за условий evaluation-only. Заказчик разрешил публикацию агрегированных метрик и не разрешает обучение на наборе или перераспространение самих данных.

Для проверки использована фоновая копия набора из двух parquet-файлов. Хеши исходных файлов лежат в `source.json`. Скрипт `eval/prepare_pii_bench.py` создает `text_input.jsonl` и пустой каталог `images`, чтобы запускать обычный `predict.py` без особого режима. Оценка запускалась на финальном решении без изменения правил.

## Адаптация классов

PII-Bench размечен по другим классам. Перед сравнением классы решения переведены по смыслу. `NAME` собирается из `ФАМИЛИЯ`, `ИМЯ` и `ОТЧЕСТВО`. `ADDRESS` собирается из `ИНДЕКС`, `СТРАНА`, `ГОРОД`, `УЛИЦА`, `ДОМ_КВАРТИРА` и `МЕСТОПОЛОЖЕНИЕ`. `PASSPORT_NUMBER` собирается из `ПАСПОРТ_СЕРИЯ` и `ПАСПОРТ_НОМЕР`. Классы email, телефона, карты, CVC, СНИЛС, токена, ИНН и ОГРН переводятся напрямую. ИНН двух видов объединяется в `INN`. ОГРН из 15 цифр считается `OGRNIP`, из 13 цифр `OGRN`. `КПП` исключен, потому что его нет среди 51 класса заказчика. Соседние предсказания одного смыслового типа склеиваются, если между ними только пробел или знак препинания.

Это адаптация под метрику заказчика. Официальный `score` PII-Bench не считается, потому что у набора другая гранулярность и другие типы.

## Результат

| Показатель | Значение |
|---|---:|
| Записей | 1810 |
| Типов | 12 |
| Exact micro F1 | 0.7812 |
| Exact macro F1 | 0.7056 |
| Soft micro F1 | 0.8179 |
| Soft macro F1 | 0.7374 |
| Средний IoU | 0.9855 |
| Macro Q по 12 типам | 0.7273 |

На `entity` macro Q равна 0.7003, на `domain` 0.7619. Полные метрики по типам лежат в `metrics.md` и `metrics.json`. Слабые типы это `OGRNIP` с 0, `ADDRESS` с 0.3045, `CVC` с 0.3789, `BANK_CARD_NUMBER` с 0.6411 и `TOKEN` с 0.6525. Типы `INN`, `OGRN`, `SNILS`, `EMAIL` и `PHONE_NUMBER` получили Q выше 0.97.

PII-Bench проверяет только текстовую ветку. Графическая часть, OCR и рамки на этом наборе не проверяются. Метрика качества на PII-Bench не входит в `Score` заказчика.

## Воспроизведение

Нужны локальные `pii_entity.parquet` и `pii_domain.parquet` из разрешенной копии набора.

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
  --out evaluation/pii_bench/metrics.json \
  --md evaluation/pii_bench/metrics.md
```

Источник набора находится по ссылке [raft-security-lab/pii-bench](https://huggingface.co/datasets/raft-security-lab/pii-bench).
