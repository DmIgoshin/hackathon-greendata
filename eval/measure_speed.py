"""Измеряет задержку по документам и расход ресурсов на обычном входе predict.py.

Выходные файлы совпадают с predict.py. Задержка считается для каждого текста и для
каждой страницы отдельно. Время первого вызова модели учитывается как warmup и в
выборку задержки не входит. Пиковые значения памяти собраны фоновым опросом psutil
по дереву процессов, если psutil доступен.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import predict
from detectors import cascade


class MemorySampler(threading.Thread):
    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_main = 0
        self.peak_tree = 0

    def run(self):
        try:
            import psutil
        except ImportError:
            return
        process = psutil.Process(os.getpid())
        while not self.stop_event.is_set():
            try:
                main = process.memory_info().rss
                total = main
                for child in process.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                self.peak_main = max(self.peak_main, main)
                self.peak_tree = max(self.peak_tree, total)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


def quantile(values, part):
    ordered = sorted(values)
    index = max(0, math.ceil(part * len(ordered)) - 1)
    return ordered[index]


def distribution(values):
    return {
        'count': len(values),
        'p50_ms': round(statistics.median(values), 1),
        'p95_ms': round(quantile(values, 0.95), 1),
        'p99_ms': round(quantile(values, 0.99), 1),
        'mean_ms': round(statistics.fmean(values), 1),
        'max_ms': round(max(values), 1),
    }


def read_rss_mb(value):
    if sys.platform == 'darwin':
        return value / (1024 * 1024)
    return value / 1024


def timed_rows(rows):
    while True:
        started = time.perf_counter()
        try:
            row = next(rows)
        except StopIteration:
            break
        yield row, (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.result.parent.mkdir(parents=True, exist_ok=True)

    images_dir = args.input / 'images'
    if not images_dir.is_dir():
        images_dir = args.input / 'imgs'
    if not images_dir.is_dir():
        raise SystemExit(f'нет каталога images в {args.input}')

    sampler = MemorySampler()
    sampler.start()
    started = time.perf_counter()
    warmup_started = time.perf_counter()
    predict.predict_text('Иванов Иван Иванович, телефон +7 999 111-22-33')
    warmup_seconds = time.perf_counter() - warmup_started

    text_latency = []
    text_out = args.output / 'text_pred.jsonl'
    with text_out.open('w', encoding='utf-8', newline='\n') as handle:
        rows = predict._text_rows(args.input / 'text_input.jsonl', tuple(cascade.SOURCES), None)
        for row, elapsed_ms in timed_rows(rows):
            text_latency.append(elapsed_ms)
            predict._jsonl(handle, row)

    image_latency = []
    page_count = 0
    img_out = args.output / 'img_pred.jsonl'
    with img_out.open('w', encoding='utf-8', newline='\n') as handle:
        rows = predict._image_rows(images_dir, tuple(cascade.SOURCES), None)
        for row, elapsed_ms in timed_rows(rows):
            image_latency.append(elapsed_ms)
            page_count += 1
            predict._jsonl(handle, row)

    elapsed = time.perf_counter() - started
    sampler.stop()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_main_mb = max(sampler.peak_main / (1024 * 1024), read_rss_mb(usage.ru_maxrss))
    result = {
        'input': str(args.input),
        'environment': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'python': platform.python_version(),
            'cpu_count': os.cpu_count(),
            'warmup_seconds': round(warmup_seconds, 2),
        },
        'total_seconds': round(elapsed, 2),
        'text': distribution(text_latency),
        'image_page': distribution(image_latency),
        'pages': page_count,
        'resources': {
            'peak_main_rss_mb': round(peak_main_mb, 1),
            'peak_tree_rss_mb': round(sampler.peak_tree / (1024 * 1024), 1),
            'cpu_user_seconds': round(usage.ru_utime, 2),
            'cpu_system_seconds': round(usage.ru_stime, 2),
            'children_user_seconds': round(child_usage.ru_utime, 2),
            'children_system_seconds': round(child_usage.ru_stime, 2),
        },
        'text_latency_ms': [round(value, 1) for value in text_latency],
        'image_page_latency_ms': [round(value, 1) for value in image_latency],
    }
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('text_latency_ms', 'image_page_latency_ms')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
