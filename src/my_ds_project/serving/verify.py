"""Compare service predictions with recorded test metrics."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
import uuid
from pathlib import Path

import boto3
import numpy as np
from botocore.config import Config
from sklearn.metrics import f1_score


def multipart(data: bytes) -> tuple[bytes, str]:
    boundary = "----verify-" + uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="image.png"\r\nContent-Type: image/png\r\n\r\n'
    ).encode()
    return head + data + f"\r\n--{boundary}--\r\n".encode(), boundary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/v1")
    p.add_argument("--url", default=os.getenv("SERVICE_URL", "http://localhost:8080"))
    p.add_argument("--metrics")
    p.add_argument(
        "--s3-prefix",
        default=os.getenv(
            "MODEL_S3_PREFIX",
            "models/cifar10-simple-cnn/grid-3-train.lr=0.001-train.batch_size=64",
        ),
    )
    p.add_argument("--loss-tol", type=float, default=0.02)
    p.add_argument("--acc-tol", type=float, default=0.01)
    p.add_argument("--f1-tol", type=float, default=0.01)
    a = p.parse_args()
    ann = json.loads((Path(a.data) / "annotations/test.json").read_text())["images"]
    probs = []
    ys = []
    for item in ann:
        payload, boundary = multipart((Path(a.data) / item["file_name"]).read_bytes())
        req = urllib.request.Request(
            a.url + "/predict",
            data=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req) as response:
            probs.append(json.load(response)["probabilities"])
        ys.append(int(item["label"]))
    arr = np.asarray(probs, dtype=np.float64)  # type: ignore[no-untyped-call]
    y = np.asarray(ys)
    pred = arr.argmax(1)
    vals = {
        "test_loss": float(-np.log(np.clip(arr[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "test_acc": float((pred == y).mean()),
        "test_f1": float(f1_score(y, pred, average="macro")),
    }
    metrics_path = Path(a.metrics or "/tmp/serving-metrics.json")
    if not a.metrics:
        client = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY", "admin"),
            aws_secret_access_key=os.getenv("S3_SECRET_KEY", "admin123"),
            config=Config(s3={"addressing_style": "path"}),
            region_name="us-east-1",
        )
        client.download_file(
            os.getenv("S3_BUCKET", "my-ds-bucket"),
            a.s3_prefix.rstrip("/") + "/metrics.json",
            str(metrics_path),
        )
    ref = json.loads(metrics_path.read_text())
    print("metric,training,service,difference")
    bad = False
    for key, tol in [("test_loss", a.loss_tol), ("test_acc", a.acc_tol), ("test_f1", a.f1_tol)]:
        diff = vals[key] - float(ref[key])
        print(f"{key},{ref[key]:.6f},{vals[key]:.6f},{diff:+.6f}")
        bad |= abs(diff) > tol
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
