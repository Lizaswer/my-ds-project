"""Concurrent client-side latency benchmark."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np


def one(url: str, data: bytes) -> tuple[float, bool]:
    started = time.perf_counter()
    try:
        boundary = "----load-" + uuid.uuid4().hex
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="image.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        payload = head + data + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            url + "/predict",
            data=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=60).read()
        return (time.perf_counter() - started) * 1000, True
    except Exception:
        return (time.perf_counter() - started) * 1000, False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/v1")
    p.add_argument("--url", default=os.getenv("SERVICE_URL", "http://localhost:8080"))
    p.add_argument("--workers", default="1,2,5,10")
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw", default="reports/load_test.csv")
    p.add_argument("--report", default="reports/load_test.md")
    a = p.parse_args()
    rng = random.Random(a.seed)
    items = json.loads((Path(a.data) / "annotations/test.json").read_text())["images"]
    images = [(Path(a.data) / x["file_name"]).read_bytes() for x in items]
    rows = []
    for workers in map(int, a.workers.split(",")):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda _: one(a.url, rng.choice(images)), range(a.warmup)))
            started = time.perf_counter()
            results = list(pool.map(lambda _: one(a.url, rng.choice(images)), range(a.requests)))
            elapsed = time.perf_counter() - started
        lat = [ms for ms, ok in results if ok]
        errors = len(results) - len(lat)
        rows.append(
            (
                workers,
                len(results),
                errors,
                len(lat) / elapsed,
                np.mean(lat),
                np.median(lat),
                np.percentile(lat, 90),
                np.percentile(lat, 95),
            )
        )
    Path(a.raw).parent.mkdir(exist_ok=True)
    Path(a.report).parent.mkdir(exist_ok=True)
    with open(a.raw, "w", newline="") as f:
        csv.writer(f).writerows(
            [
                (
                    "workers",
                    "requests",
                    "errors",
                    "rps",
                    "mean_ms",
                    "median_ms",
                    "p90_ms",
                    "p95_ms",
                ),
                *rows,
            ]
        )
    lines = (
        [
            "# Load test",
            "",
            "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | "
            "p90, мс | p95, мс |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        + ["| %d | %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f |" % row for row in rows]
        + [
            "",
            "Triton: 2 CPU instances, dynamic batching 500 мкс.",
            "",
            "При росте workers RPS растет до насыщения CPU, затем прирост прекращается, "
            "а задержка увеличивается из-за очереди и конкуренции за CPU.",
        ]
    )
    Path(a.report).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
