from data import time_horizon_1_0_data, run_weights
from pandas.testing import assert_series_equal


def assert_weights_match(df, weights):
    expected = df["invsqrt_task_weight"]
    assert_series_equal(
        weights.round(7),
        expected.round(7),
        check_names=False,
    )

def test_data():
    th_1_0_data = time_horizon_1_0_data()
    weights = run_weights(th_1_0_data)
    assert_weights_match(th_1_0_data, weights)
