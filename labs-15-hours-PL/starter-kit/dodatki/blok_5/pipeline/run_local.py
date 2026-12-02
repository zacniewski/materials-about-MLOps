"""Run the KFP example locally, without Kubernetes or Docker."""

from kfp import local

from pipeline.churn_pipeline import churn_pipeline


def main() -> None:
    local.init(
        runner=local.SubprocessRunner(use_venv=False),
        pipeline_root="./local_outputs",
    )
    churn_pipeline(n_samples=1000, seed=42)
    print("Lokalny pipeline zakończony; artefakty są w ./local_outputs.")


if __name__ == "__main__":
    main()