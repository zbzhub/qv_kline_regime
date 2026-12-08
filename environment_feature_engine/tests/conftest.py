import pandas as pd
import pytest

from environment_features.demo import generate_demo_bundle


@pytest.fixture(scope="session")
def demo_bundle():
    return generate_demo_bundle(days=180, end="2026-07-10", seed=23)


@pytest.fixture(scope="session")
def demo_as_of():
    return pd.Timestamp("2026-07-10T12:00:00Z")
