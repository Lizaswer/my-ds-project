"""Download a trained checkpoint and build a Triton ONNX model repository."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import boto3
import torch
import yaml
from botocore.config import Config

from my_ds_project.train import SimpleCNN


def s3_client() -> Any:
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY", "admin"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY", "admin123"),
        config=Config(s3={"addressing_style": "path"}),
        region_name="us-east-1",
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--s3-prefix",
        default=os.getenv(
            "MODEL_S3_PREFIX",
            "models/cifar10-simple-cnn/grid-3-train.lr=0.001-train.batch_size=64",
        ),
    )
    p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "cifar_cnn"))
    p.add_argument("--repository", default="model_repository")
    p.add_argument("--bucket", default=os.getenv("S3_BUCKET", "my-ds-bucket"))
    p.add_argument("--checkpoint", help="local checkpoint, skips S3 download")
    p.add_argument("--config", help="local training config")
    args = p.parse_args()
    root = Path(args.repository) / args.model_name / "1"
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config) if args.config else Path("/tmp/serving-config.yaml")
    ckpt = Path(args.checkpoint) if args.checkpoint else Path("/tmp/serving-model.pt")
    if not args.checkpoint:
        s = s3_client()
        s.download_file(args.bucket, f"{args.s3_prefix.rstrip('/')}/model.pt", str(ckpt))
    if not args.config:
        s3_client().download_file(
            args.bucket, f"{args.s3_prefix.rstrip('/')}/config.yaml", str(cfg_path)
        )
    cfg = yaml.safe_load(cfg_path.read_text())
    model_type = cfg.get("model", {}).get("type", "simple_cnn")
    if model_type == "linear":
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    else:
        model = SimpleCNN(channels=cfg["model"]["params"]["channels"])
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    out = root / "model.onnx"
    torch.onnx.export(
        model,
        torch.randn(2, 3, 32, 32),
        str(out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        external_data=False,
    )
    (
        Path(args.repository) / args.model_name / "config.pbtxt"
    ).write_text(f"""name: "{args.model_name}"
backend: "onnxruntime"
max_batch_size: 64
input [ {{ name: "input" data_type: TYPE_FP32 dims: [ 3, 32, 32 ] }} ]
output [ {{ name: "logits" data_type: TYPE_FP32 dims: [ 10 ] }} ]
dynamic_batching {{ max_queue_delay_microseconds: 500 }}
instance_group [ {{ count: 2 kind: KIND_CPU }} ]
""")
    print(f"Built {out}")


if __name__ == "__main__":
    main()
