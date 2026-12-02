import pytest


@pytest.fixture
def sample_data() -> list[float]:
    return [10.0, 20.0, 30.0]
