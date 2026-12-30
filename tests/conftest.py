import numpy as np
import pytest


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(42)
    x = np.linspace(start=0, stop=10, num=100)
    noise = rng.normal(loc=0.0, scale=1.5, size=x.shape)

    m = 0.5
    b = 3

    return x, m*x + b + noise
