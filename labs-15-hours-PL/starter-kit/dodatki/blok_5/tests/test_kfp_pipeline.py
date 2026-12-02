from pipeline.churn_pipeline import compile_pipeline


def test_pipeline_compiles_to_yaml(tmp_path) -> None:
    output = tmp_path / "pipeline.yaml"

    compile_pipeline(output)

    text = output.read_text(encoding="utf-8")
    assert "mlops-course-local-demo" in text
    assert "generate-dataset" in text
    assert "evaluate-model" in text