from ml_common import get_logger

logger = get_logger(__name__)


def predict(model: dict[str, float], inputs: list[float]) -> list[float]:
    logger.info("Running inference on %d inputs", len(inputs))
    offset = model.get("baseline_mean", 0.0)
    return [x - offset for x in inputs]
