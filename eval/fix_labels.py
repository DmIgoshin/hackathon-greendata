"""Починка смещений в public/labels/text_labels.jsonl.

В публичном примере в 12 местах 10 документов в текст вставлено fake.,
а позиции в разметке остались от текста без вставок. Сдвиг доходит до
10 символов и ломает IoU через порог 0.5

    python3 fix_labels.py --input <каталог input> --labels <каталог labels> --out <куда>

Пишет text_labels.jsonl с позициями по опубликованному тексту.
"""
import argparse
import json
import os

MARK = 'fake.'


def clean_map(text):
    """Карта из индексов текста без fake. в индексы опубликованного текста."""
    mapping = []
    i = 0
    while i < len(text):
        if text.startswith(MARK, i):
            i += len(MARK)
            continue
        mapping.append(i)
        i += 1
    mapping.append(len(text))
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    texts = {}
    with open(os.path.join(a.input, 'text_input.jsonl'), encoding='utf-8') as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                texts[obj['id']] = obj['text']

    os.makedirs(a.out, exist_ok=True)
    fixed_docs = shifted = lost = 0
    with open(os.path.join(a.out, 'text_labels.jsonl'), 'w', encoding='utf-8') as out:
        with open(os.path.join(a.labels, 'text_labels.jsonl'), encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = texts[rec['id']]
                mapping = clean_map(text)
                clean = text.replace(MARK, '')
                changed = False
                ents = []
                for ent in rec['entities']:
                    start, end = ent['start'], ent['end']
                    if text[start:end] == ent.get('text'):
                        ents.append(ent)
                        continue
                    if clean[start:end] == ent.get('text'):
                        fixed = dict(ent, start=mapping[start], end=mapping[end])
                        fixed['text'] = text[fixed['start']:fixed['end']]
                        ents.append(fixed)
                        changed = True
                        shifted += 1
                        continue
                    lost += 1
                    ents.append(ent)
                if changed:
                    fixed_docs += 1
                rec['entities'] = ents
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('документов со сдвигом {}, сущностей поправлено {}, не удалось {}'
          .format(fixed_docs, shifted, lost))


if __name__ == '__main__':
    main()
