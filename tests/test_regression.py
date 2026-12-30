import pytest
import numpy as np
from data import time_horizon_1_0_data, run_weights
from regression import centered_gd_logistic, LogisticRegression, compute_time_horizon
from sklearn.linear_model import LogisticRegression as SKLogisticRegression


def sk_logistic_fit(x, y, weights, slope_penalty_factor):
    sk_logistic = SKLogisticRegression(C=1/slope_penalty_factor, tol=1e-10)
    sk_logistic.fit(x.reshape(-1, 1), y, sample_weight=weights)

    a = sk_logistic.intercept_[0]
    b = sk_logistic.coef_[0][0]
    
    return sk_logistic, a, b

def test_regression():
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
