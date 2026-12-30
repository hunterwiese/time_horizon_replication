import pytest
from trend import ols_fit
from sklearn.linear_model import LinearRegression


def sk_linear_fit(x, y):
    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)
    m = model.coef_[0]
    b = model.intercept_
    return m, b

def test_trend(linear_data):
    x,y = linear_data
    ols_m, ols_b = ols_fit(x, y)
    sk_m, sk_b = sk_linear_fit(x, y)
    assert ols_m == pytest.approx(sk_m, abs=1e-10)
    assert ols_b == pytest.approx(sk_b, abs=1e-10)
