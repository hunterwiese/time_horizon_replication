import pytest
import numpy as np
from correlate import pearson_correlation, pearson_correlation_from_ols


def test_correlate(linear_data):
    x,y = linear_data
    assert pearson_correlation(x,y) == pytest.approx(pearson_correlation_from_ols(x,y), abs=1e-10) == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-10)
