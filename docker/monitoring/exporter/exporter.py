import csv
import logging
import random
import time
from pathlib import Path

import requests
from clearml import Dataset
from prometheus_client import Gauge, start_http_server
from sklearn.metrics import accuracy_score, f1_score


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

MODELS = ["sentiment_v1", "sentiment_v2"]
API_URL = "http://127.0.0.1:8090/serve"
SAMPLE_SIZE = 200
INTERVAL = 900


accuracy_metric = Gauge(
    "ml_model_accuracy",
    "Accuracy on reference dataset",
    ["model"],
)

f1_metric = Gauge(
    "ml_model_f1_score",
    "Macro F1 score on reference dataset",
    ["model"],
)

evaluation_success = Gauge(
    "ml_model_evaluation_success",
    "Whether the last evaluation succeeded",
    ["model"],
)

last_success = Gauge(
    "ml_model_last_success_timestamp_seconds",
    "Timestamp of the last successful evaluation",
    ["model"],
)

evaluation_duration = Gauge(
    "ml_model_evaluation_duration_seconds",
    "Evaluation duration in seconds",
    ["model"],
)


def load_dataset():
    dataset = Dataset.get(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version="1.1.1",
    )

    path = Path(dataset.get_local_copy()) / "raw_test.csv"

    with path.open(encoding="utf-8", newline="") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["Review"].strip()
        ]

    logging.info("Loaded %s reviews", len(rows))

    return random.Random(42).sample(rows, SAMPLE_SIZE)


def evaluate(model, samples):
    started = time.monotonic()

    actual = []
    predicted = []

    with requests.Session() as session:
        for sample in samples:
            response = session.post(
                f"{API_URL}/{model}",
                json={"text": sample["Review"]},
                timeout=10,
            )

            response.raise_for_status()

            prediction = int(response.json()["prediction"])

            if prediction not in (1, 2):
                raise ValueError(f"Unknown prediction: {prediction}")

            actual.append(int(sample["Polarity"]))
            predicted.append(prediction)

    accuracy = accuracy_score(actual, predicted)
    f1 = f1_score(
        actual,
        predicted,
        labels=[1, 2],
        average="macro",
        zero_division=0,
    )

    accuracy_metric.labels(model=model).set(accuracy)
    f1_metric.labels(model=model).set(f1)

    evaluation_success.labels(model=model).set(1)
    last_success.labels(model=model).set_to_current_time()

    evaluation_duration.labels(model=model).set(
        time.monotonic() - started
    )

    logging.info(
        "%s: accuracy=%.4f, f1=%.4f",
        model,
        accuracy,
        f1,
    )


if __name__ == "__main__":
    start_http_server(19100, addr="127.0.0.1")

    logging.info("Exporter started on port 19100")

    for model in MODELS:
        evaluation_success.labels(model=model).set(0)
        last_success.labels(model=model).set(0)

    samples = None

    while True:
        if samples is None:
            try:
                samples = load_dataset()
            except Exception:
                logging.exception("Failed to load dataset")
                time.sleep(60)
                continue

        for model in MODELS:
            try:
                evaluate(model, samples)
            except Exception:
                logging.exception("Evaluation failed: %s", model)
                evaluation_success.labels(model=model).set(0)

        time.sleep(INTERVAL)