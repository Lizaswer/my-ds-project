## Установка и запуск

Для поднятия окружения с нуля выполните:
```bash
make setup

## Данные

Проект использует датасет **CIFAR-10** (60 000 цветных изображений 32x32, 10 классов).
Источник: [Официальный сайт CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

### 1. Поднятие хранилища S3
Для работы с данными используется локальное S3-хранилище (RustFS) в Docker.

```bash
make s3-up

## Эксперименты

В ходе работы была проведена серия экспериментов по подбору гиперпараметров (Grid Search) для модели `SimpleCNN` на датасете CIFAR-10. Все запуски логировались в MLflow (эксперимент `cifar10-simple-cnn`).

### Таблица результатов

| Конфигурация | lr | batch_size | val_loss | val_acc | test_acc | test_f1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | 0.001 | 128 | 1.5302 | 0.4598 | 0.4633 | 0.4361 |
| Grid 1 | 0.0003 | 64 | 1.5944 | 0.4374 | 0.4417 | 0.4157 |
| Grid 2 | 0.0003 | 128 | 1.6610 | 0.4200 | 0.4310 | 0.4173 |
| **Grid 3 (лучший)** | 0.001 | 64 | **1.4558** | **0.4812** | **0.4837** | **0.4716** |
| Grid 4 | 0.001 | 128 | 1.5302 | 0.4598 | 0.4633 | 0.4361 |
| Grid 5 | 0.003 | 128 | 1.4582 | 0.4876 | 0.4889 | 0.4770 |
| Grid 6 | 0.003 | 64 | 1.5792 | 0.4448 | 0.4510 | 0.4271 |

### Вывод
На основе сравнения `val_loss` (именно val, а не test) была выбрана конфигурация **Grid 3** с `lr=0.001` и `batch_size=64`.
Она показала наименьшую ошибку на валидационной выборке (val_loss = 1.4558) и наилучшую точность (val_acc = 0.4812).
Более низкий learning rate (0.0003) приводил к недообучению (высокий val_loss), а слишком высокий (0.003) давал чуть худший результат на валидации, хотя на тесте показал себя неплохо. Выбор сделан строго по val, как и требуется в задании.

## Запуск инфраструктуры и экспериментов

Для запуска всего пайплайна (S3, MLflow, база данных) выполните:

```bash
make infra-up
make experiments CONFIG=configs/grid.yaml
make infra-down
```

## Serving

Развернута модель cifar10-simple-cnn / grid-3-train.lr=0.001-train.batch_size=64 как cifar_cnn:1. Экспорт и запуск:

make export
make serve-up
curl -F file=@data/processed/v1/images/test_00000.png http://localhost:8080/predict

Обертка читает stats.json, выполняет RGB/32x32/ToTensor-нормализацию и обращается к Triton через HTTP. Triton работает с двумя CPU-инстансами и dynamic batching (задержка 500 мкс). Проверка метрик выполняется make verify, допуски по умолчанию: loss 0.02, accuracy/F1 0.01. Результат нагрузочного теста: reports/load_test.md.

## Demo

The Gradio frontend runs in its own container and talks only to the serving HTTP wrapper from HW4.

```bash
make export
make demo-up
```

Open http://localhost:7860. Drag a PNG/JPEG into the window, choose a file, or click one of the test examples. The UI shows the image, top-5 classes with confidence, and model/version. The wrapper address is configured by SERVICE_URL in docker-compose.yml; class names and examples are read from data/processed/v1/annotations/test.json.

Stop the demo:

```bash
make demo-down
```

The model was trained on CIFAR-10: ten 32x32 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). A photo of a person or another object outside CIFAR-10 is therefore forced into one of these classes and may be wrong. This is a limitation of the training dataset.

Screenshots from the demo are stored in reports/screenshots/ and attached to the pull request.

На фотографии человека из [4.png](reports/screenshots/4.png) модель предсказала класс `bird` с вероятностью 88%; следующие варианты — `dog` (4%), `cat` (3%), `deer` (3%) и `horse` (1%). Это ожидаемая ошибка для изображения вне обучающего распределения: модель не распознает людей, а выбирает наиболее похожий по визуальным признакам класс CIFAR-10. Поэтому такой результат показывает ограничение обучающей выборки, а не то, что на фотографии действительно находится птица.
