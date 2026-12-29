
from data import get_model_release_dates, paper_df_with_recomputed_weights
from regression import th_logistic_fit, time_horizon_from_logistic
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
from collections import defaultdict


GPT_2_RELEASE_DATE = datetime(2019, 2, 14)

def calculate_r2(y, y_pred):
    return 1 - np.sum((y - y_pred)**2) / np.sum((y - np.mean(y))**2)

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
    r2 = calculate_r2(y, m*x + b)
    return m, b, y_values, r2

def add_custom_y_ticks(ax):
    tick_minutes = np.array([
        1, 2, 4, 8, 15, 30,
        60, 120, 240, 480, 900, 1800,
        3600, 7200, 14400,
    ]) / 60

    tick_labels = [
        "1 sec", "2 sec", "4 sec", "8 sec", "15 sec", "30 sec",
        "1 min", "2 min", "4 min", "8 min", "15 min", "30 min",
        "1 hr", "2 hrs", "4 hrs",
    ]

    ax.set_yticks(tick_minutes)
    ax.set_yticklabels(tick_labels)

def set_th_axes_and_title(ax, success_rate):
    ax.set_title("Length of tasks AI agents have been able to complete autonomously")
    ax.set_ylabel(f"Task time (for humans) that model completes\nwith {int(success_rate*100)}% success rate")
    ax.set_xlabel("Model release date")
    ax.set_yscale('log', base=2)
    add_custom_y_ticks(ax)

def add_plot_text(ax, r2, doubling_time):
    ax.text(
        0.98, 0.02,
        f"Doubling time: {int(doubling_time)} days\n$R^2 = {r2:.3f}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
    )
    
def plot_time_horizons(time_horizons, success_rate):
    fig, ax = plt.subplots()
    set_th_axes_and_title(ax, success_rate)
    ax.scatter(time_horizons["release_date"], time_horizons["time_horizon"], color="blue")
    m, b, y, r2 = fit_trend_line(time_horizons["release_date"], time_horizons["time_horizon"])
    ax.plot(time_horizons["release_date"], y, color="black")
    add_custom_y_ticks(ax)
    add_plot_text(ax, r2, 1/m)

if __name__ == '__main__':
    df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    time_horizons_0_5 = compute_time_horizons_1_0(df, model_release_dates, success_rate=0.5)
    time_horizons_0_8 = compute_time_horizons_1_0(df, model_release_dates, success_rate=0.8)
    plot_time_horizons(time_horizons_0_5, success_rate = 0.5)
    plot_time_horizons(time_horizons_0_8, success_rate = 0.8)
    plt.show()