"""Small, dependency-light KFP pipeline for demonstrating orchestration."""

import argparse
from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


@dsl.component(base_image="python:3.12-slim")
def generate_dataset(n_samples: int, seed: int, dataset: Output[Dataset]) -> None:
    import csv
    import random

    rng = random.Random(seed)
    with open(dataset.path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["signal", "churn"])
        for _ in range(n_samples):
            signal = rng.random()
            label = int(signal >= 0.65)
            writer.writerow([signal, label])


@dsl.component(base_image="python:3.12-slim")
def validate_dataset(dataset: Input[Dataset], quality: Output[Metrics]) -> None:
    import csv

    with open(dataset.path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["churn"] not in {"0", "1"} for row in rows):
        raise ValueError("Dataset jest pusty albo target churn ma niepoprawne wartości")
    quality.log_metric("rows", len(rows))
    quality.log_metric("positive_rate", sum(row["churn"] == "1" for row in rows) / len(rows))


@dsl.component(base_image="python:3.12-slim")
def train_threshold_model(
    dataset: Input[Dataset],
    model: Output[Model],
    test_dataset: Output[Dataset],
) -> None:
    import csv
    import json

    with open(dataset.path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    split = max(1, int(len(rows) * 0.8))
    train_rows, test_rows = rows[:split], rows[split:]
    positives = [float(row["signal"]) for row in train_rows if row["churn"] == "1"]
    negatives = [float(row["signal"]) for row in train_rows if row["churn"] == "0"]
    if not positives or not negatives:
        raise ValueError("Trening wymaga obu klas targetu")
    threshold = (sum(positives) / len(positives) + sum(negatives) / len(negatives)) / 2
    with open(model.path, "w", encoding="utf-8") as handle:
        json.dump({"signal_threshold": threshold}, handle)
    with open(test_dataset.path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["signal", "churn"])
        writer.writeheader()
        writer.writerows(test_rows)


@dsl.component(base_image="python:3.12-slim")
def evaluate_model(
    model: Input[Model],
    test_dataset: Input[Dataset],
    metrics: Output[Metrics],
) -> None:
    import csv
    import json

    with open(model.path, encoding="utf-8") as handle:
        threshold = json.load(handle)["signal_threshold"]
    with open(test_dataset.path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Zbiór testowy jest pusty")
    correct = sum(
        int(float(row["signal"]) >= threshold) == int(row["churn"])
        for row in rows
    )
    metrics.log_metric("accuracy", correct / len(rows))
    metrics.log_metric("test_rows", len(rows))


@dsl.pipeline(name="mlops-course-local-demo")
def churn_pipeline(n_samples: int = 1000, seed: int = 42) -> None:
    data = generate_dataset(n_samples=n_samples, seed=seed)
    checked = validate_dataset(dataset=data.outputs["dataset"])
    trained = train_threshold_model(dataset=data.outputs["dataset"])
    trained.after(checked)
    evaluate_model(
        model=trained.outputs["model"],
        test_dataset=trained.outputs["test_dataset"],
    )


def compile_pipeline(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(churn_pipeline, package_path=str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("pipeline/churn_pipeline.yaml"))
    args = parser.parse_args()
    compile_pipeline(args.output)
    print(f"Pipeline KFP skompilowany: {args.output}")


if __name__ == "__main__":
    main()