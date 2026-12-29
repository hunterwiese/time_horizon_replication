
from data import get_model_release_dates, paper_df_with_recomputed_weights
from regression import th_logistic_fit, time_horizon_from_logistic
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
from collections import defaultdict


GPT_2_RELEASE_DATE = datetime(2019, 2, 14)

def UpdateTimeHorizonsDict(time_horizons, alias, release_date, th):
    time_horizons["alias"].append(alias)
    time_horizons["release_date"].append(release_date)
    time_horizons["time_horizon"].append(th)

def compute_time_horizons_1_0(df, model_release_dates, success_rate = 0.5, shortest_task_imputation=False):
    time_horizons = defaultdict(list)
    for alias in df["alias"].unique():
        model_data = df.loc[df["alias"] == alias]
        fit = th_logistic_fit(model_data)
        release_date = model_release_dates[alias]
        if not fit.converged:
            if (fit.single_class is None):
                raise ValueError(f"Fit for model {alias} failed for non single class data: {fit}")
            if shortest_task_imputation and fit.single_class == 0:
                shortest_task_time = model_data["human_minutes"].min()
                UpdateTimeHorizonsDict(time_horizons, alias, release_date, shortest_task_time)
            continue
        UpdateTimeHorizonsDict(time_horizons, alias, release_date, time_horizon_from_logistic(fit, success_rate))

    df = pd.DataFrame(time_horizons).sort_values(by="release_date")
    return df

def number_dates(dates):
    dates = pd.to_datetime(dates)
    return (dates - GPT_2_RELEASE_DATE).dt.days

def unnumber_dates(days):
    return pd.to_datetime(GPT_2_RELEASE_DATE) + pd.to_timedelta(days, unit='D')

def ols_fit(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    m = np.sum((x - x_mean)*(y - y_mean)) / np.sum(np.square(x - x_mean))
    b = y_mean - m*x_mean
    return m, b

def fit_trend_line(release_dates, time_horizons):
    x = number_dates(release_dates).to_numpy(copy=True)
    y = np.log2(time_horizons.to_numpy(copy=True))
    m, b = ols_fit(x,y)
    y_values = np.power(2, m*x + b)
    return m, b, y_values

def plot_time_horizons(time_horizons, title):
    fig, ax = plt.subplots()
    ax.set_title(title)
    plt.scatter(time_horizons["release_date"], time_horizons["time_horizon"], color="blue")
    plt.yscale('log', base=2)
    m, b, y = fit_trend_line(time_horizons["release_date"], time_horizons["time_horizon"])
    plt.plot(time_horizons["release_date"], y, color="black")

if __name__ == '__main__':
    df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    time_horizons_0_5 = compute_time_horizons_1_0(df, model_release_dates, success_rate=0.5)
    time_horizons_0_8 = compute_time_horizons_1_0(df, model_release_dates, success_rate=0.8)
    plot_time_horizons(time_horizons_0_5, "50% Success Rate Time Horizons")
    plot_time_horizons(time_horizons_0_8, "80% Success Rate Time Horizons")
    plt.show()