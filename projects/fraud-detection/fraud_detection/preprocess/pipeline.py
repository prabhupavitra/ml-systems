from ml_common import get_logger

logger = get_logger(__name__)


def run_preprocessing(records: list[float]) -> list[float]:
    logger.info("Preprocessing %d records", len(records))
    return [float(x) for x in records if x is not None]
