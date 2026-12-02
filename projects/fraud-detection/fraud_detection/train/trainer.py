from ml_common import get_logger

logger = get_logger(__name__)


def train_model(features: list[float]) -> dict[str, float]:
    if not features:
        raise ValueError("Cannot train on empty features")
    mean_val = sum(features) / len(features)
    logger.info("Trained model with mean=%.4f", mean_val)
    return {"baseline_mean": mean_val}
