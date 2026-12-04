"""Small Gradio UI that talks to the serving HTTP wrapper."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import gradio as gr
import requests

SERVICE_URL = os.getenv("SERVICE_URL", "http://serving:8080").rstrip("/")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "10"))
TEST_DATA = Path(os.getenv("TEST_DATA_PATH", "/app/data/processed/v1"))
ANNOTATIONS = TEST_DATA / "annotations" / "test.json"


def _load_data() -> tuple[list[str], list[str]]:
    try:
        payload = json.loads(ANNOTATIONS.read_text())
        names = [str(name) for name in payload["classes"]]
        examples: list[str] = []
        seen: set[int] = set()
        for item in payload["images"]:
            label = int(item["label"])
            if label not in seen and len(examples) < 5:
                examples.append(str(TEST_DATA / item["file_name"]))
                seen.add(label)
        return names, examples
    except (OSError, KeyError, TypeError, ValueError):
        return [], []


CLASS_NAMES, EXAMPLE_PATHS = _load_data()


def predict(image: Any) -> tuple[Any, dict[str, float], str]:
    if image is None:
        raise gr.Error("Загрузите PNG или JPEG изображение.")
    try:
        if hasattr(image, "save"):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
        else:
            data = Path(str(image)).read_bytes()
        response = requests.post(
            f"{SERVICE_URL}/predict",
            files={"file": ("image.png", data, "image/png")},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise gr.Error(f"Сервис вернул ошибку ({response.status_code}): {detail}")
        result = response.json()
    except requests.Timeout as exc:
        raise gr.Error("Сервис не ответил вовремя. Проверьте, запущена ли обёртка.") from exc
    except requests.RequestException as exc:
        raise gr.Error("Не удалось подключиться к сервису модели.") from exc
    except OSError as exc:
        raise gr.Error("Не удалось прочитать изображение.") from exc

    probabilities = result.get("probabilities", [])
    labels = CLASS_NAMES or [str(i) for i in range(len(probabilities))]
    scores = {
        labels[index] if index < len(labels) else str(index): float(probability)
        for index, probability in enumerate(probabilities)
    }
    model = f"{result.get('model_name', 'unknown')}:{result.get('model_version', '?')}"
    return image, scores, model


def build_demo() -> gr.Blocks:
    description = (
        "Модель CIFAR-10 видит только 10 классов и уменьшает изображение до 32x32. "
        "Фото человека может быть ошибочно отнесено к ближайшему классу CIFAR-10."
    )
    with gr.Blocks(title="CIFAR-10 model demo") as demo:
        gr.Markdown("# CIFAR-10: что думает модель")
        gr.Markdown(description)
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="pil",
                    sources=["upload", "clipboard"],
                    label="Перетащите PNG/JPEG или выберите файл",
                )
                button = gr.Button("Предсказать", variant="primary")
            with gr.Column():
                result_image = gr.Image(label="Загруженное изображение", interactive=False)
                scores = gr.Label(num_top_classes=5, label="Топ-5 классов")
                model = gr.Textbox(label="Модель", interactive=False)
        if EXAMPLE_PATHS:
            gr.Examples(
                examples=[[path] for path in EXAMPLE_PATHS],
                inputs=image,
                label="Примеры из test (разные классы)",
            )
        button.click(predict, inputs=image, outputs=[result_image, scores, model])
        image.change(predict, inputs=image, outputs=[result_image, scores, model])
    return demo  # type: ignore[no-any-return]


if __name__ == "__main__":
    build_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(),
    )
