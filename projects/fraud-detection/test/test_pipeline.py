import pytest

from fraud_detection.inference.predictor import predict
from fraud_detection.preprocess.pipeline import run_preprocessing
from fraud_detection.train.trainer import train_model


def test_end_to_end(sample_data: list[float]) -> None:
    clean = run_preprocessing(sample_data)
    model = train_model(clean)
    assert predict(model, clean) == [-10.0, 0.0, 10.0]


def test_empty_raises() -> None:
    with pytest.raises(ValueError):
        train_model([])
