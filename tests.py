import pytest
import numpy as np
from data import time_horizon_1_0_data, run_weights
from regression import centered_gd_logistic, LogisticRegression, compute_time_horizon
from trend import ols_fit
from correlate import pearson_correlation, pearson_correlation_from_ols
from sklearn.linear_model import LinearRegression, LogisticRegression as SKLogisticRegression
from pandas.testing import assert_series_equal


def linear_data():
    rng = np.random.default_rng(42)
    x = np.linspace(start=0, stop=10, num=100)
    noise = rng.normal(loc=0.0, scale=1.5, size=x.shape)

    m = 0.5
    b = 3

    return x, m*x + b + noise

def sk_linear_fit(x, y):
    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)
    m = model.coef_[0]
    b = model.intercept_
    return m, b

def sk_logistic_fit(x, y, weights, slope_penalty_factor):
    sk_logistic = SKLogisticRegression(C=1/slope_penalty_factor, tol=1e-10)
    sk_logistic.fit(x.reshape(-1, 1), y, sample_weight=weights)

    a = sk_logistic.intercept_[0]
    b = sk_logistic.coef_[0][0]
    
    return sk_logistic, a, b

def test_weights(df, weights):
    expected = df["invsqrt_task_weight"]
    assert_series_equal(
        weights.round(7),
        expected.round(7),
        check_names=False,
    )

def data_tests():
    th_1_0_data = time_horizon_1_0_data()
    weights = run_weights(th_1_0_data)
    test_weights(th_1_0_data, weights)
    print("Data tests pass.")

def regression_tests():
    alias = "Claude 3.7 Sonnet"
    slope_penalty_factor = 0.01
    df = time_horizon_1_0_data()
    model_data = df.loc[df["alias"] == alias]

    y = model_data["score_binarized"].to_numpy(copy=True)
    weights = run_weights(model_data).to_numpy(copy=True)
    x = model_data["human_minutes"].to_numpy()
    x_log = np.log2(x)

    gd_result = centered_gd_logistic(x_log, y, weights, slope_penalty_factor, learning_rate=1.0)
    newton_logistic = LogisticRegression(x_log, y, weights, slope_penalty_factor)
    newton_result = newton_logistic.fit()
    sk_logistic, sk_a, sk_b = sk_logistic_fit(x_log, y, weights, slope_penalty_factor)

    assert compute_time_horizon(0.5, sk_a, sk_b) == pytest.approx(compute_time_horizon(0.5, gd_result.a, gd_result.b), abs=1e-5)
    assert compute_time_horizon(0.5, sk_a, sk_b) == pytest.approx(compute_time_horizon(0.5, newton_result.a, newton_result.b), abs=1e-6)
    print("Regression tests pass.")

def trend_tests():
    x,y = linear_data()
    ols_m, ols_b = ols_fit(x, y)
    sk_m, sk_b = sk_linear_fit(x, y)
    assert ols_m == pytest.approx(sk_m, abs=1e-10)
    assert ols_b == pytest.approx(sk_b, abs=1e-10)
    print("Trend tests pass.")

def correlate_tests():
    x,y = linear_data()
    assert pearson_correlation(x,y) == pearson_correlation_from_ols(x,y) == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-12)
    print("Correlate tests pass.")



if __name__ == "__main__":
    data_tests()
    regression_tests()
    trend_tests()
    correlate_tests()