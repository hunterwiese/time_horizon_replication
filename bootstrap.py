from data import MODELS_IN_PAPER, get_model_release_dates, paper_df_with_recomputed_weights
import pandas as pd
import matplotlib.pyplot as plt
from trend import compute_time_horizons_1_0, plot_time_horizons, fit_trend_line, number_dates, unnumber_dates, set_th_axes_and_title, add_plot_text
from collections import defaultdict
import numpy as np


def build_samples_struct(df):
    samples = []
    family_groups = [group for _, group in df.groupby("task_family")]
    for family_i in range(len(family_groups)):
        family_list = []
        samples.append(family_list)
        task_groups = [group for _, group in family_groups[family_i].groupby("task_id")]
        for task_i in range(len(task_groups)):
            task_list = []
            family_list.append(task_list)
            model_groups = [group for _, group in task_groups[task_i].groupby("alias")]
            for model_i in range(len(model_groups)):
                model_array = model_groups[model_i].index.to_numpy()
                task_list.append(model_array)
    return samples


def get_sample_indices(samples_struct, rng):
    model_sample_arrays = []
    family_indices = rng.integers(len(samples_struct), size=len(samples_struct))
    sampled_families = [samples_struct[i] for i in family_indices]
    for family_list in sampled_families:
        task_indices = rng.integers(len(family_list), size=len(family_list))
        sampled_tasks = [family_list[i] for i in task_indices]
        for task_list in sampled_tasks:
            for model_array in task_list:
                model_sample_arrays.append(model_array[rng.integers(len(model_array), size=len(model_array))])
    return np.concatenate(model_sample_arrays)

def save_replicant_results(results, time_horizons):
    m, b, _ = fit_trend_line(time_horizons["release_date"], time_horizons["time_horizon"])
    results["m"].append(m)
    results["b"].append(b)
    for alias in MODELS_IN_PAPER:
        model_row = time_horizons[time_horizons["alias"] == alias]
        assert len(model_row) < 2, "Duplicate model in time horizon data."
        if model_row.empty:
            results[alias].append(np.nan)
        else:
            results[alias].append(model_row["time_horizon"].iloc[0])

def get_model_bounds(bootstrap_results, time_horizons):
    lo, hi = np.array([np.nanpercentile(bootstrap_results[a], [2.5, 97.5]) for a in time_horizons["alias"]]).T
    return np.array([lo, hi])
    
def plot_bootstrap_results(time_horizons, bootstrap_results, success_rate):
    number_release_dates = number_dates(time_horizons["release_date"]).to_numpy(copy=True)
    grid = np.arange(0, number_release_dates.max() + 1)
    predictions = 2 ** (np.outer(bootstrap_results["m"], grid) + bootstrap_results["b"].to_numpy()[:, None])
    lower, upper = np.percentile(predictions, [2.5, 97.5], axis=0)
    model_bounds = get_model_bounds(bootstrap_results, time_horizons)
    bounds = get_model_bounds(bootstrap_results, time_horizons)
    yerr = np.vstack([time_horizons["time_horizon"] - bounds[0], bounds[1] - time_horizons["time_horizon"]])
    yerr = np.clip(yerr, 0, None) 
    fig, ax = plt.subplots()
    set_th_axes_and_title(ax, success_rate)
    ax.errorbar(
    time_horizons["release_date"],
    time_horizons["time_horizon"],
    yerr=yerr,
    fmt="o",
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=1.5,
    capsize=3,
    alpha=0.8,
    )
    m, b, y, r2 = fit_trend_line(time_horizons["release_date"], time_horizons["time_horizon"])
    ax.plot(time_horizons["release_date"], y, color="black")
    ax.fill_between(unnumber_dates(grid), lower, upper, color="steelblue", alpha=0.3, label="Shaded Region")
    add_plot_text(ax, r2, 1/m)    

def bootstrap(df, model_release_dates, n, seed, success_rate=0.5, output_filename="bootstrap_results.csv"):
    results = defaultdict(list)
    samples_struct = build_samples_struct(df)
    rng = np.random.default_rng(seed)
    for i in range(n):
        if i % 500 == 0:
            print(f"Bootstrap iteration: {i}")
        sample_indices = get_sample_indices(samples_struct, rng)
        resampled_df = df.iloc[sample_indices]
        time_horizons = compute_time_horizons_1_0(resampled_df, model_release_dates, success_rate)
        save_replicant_results(results, time_horizons)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_filename, index=False)
    return results_df

def calculate_doubling_times(df):
    assert (df["m"] > 0).all(), "Expected positive slopes."
    doubling_times = 1/np.array(df["m"])
    lb, ub = np.percentile(doubling_times, [2.5, 97.5])
    print(f"Doubling Time Days 95% Confidence Interval: [{lb},{ub}]")


if __name__ == '__main__':
    recompute_bootstrap_results = False
    seed = 42
    paper_df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    if recompute_bootstrap_results:
        bootstrap(paper_df, model_release_dates, 10000, seed, success_rate=0.5, output_filename="bootstrap_results_0_5.csv")
        bootstrap(paper_df, model_release_dates, 10000, seed, success_rate=0.8, output_filename="bootstrap_results_0_8.csv")
    results_50 = pd.read_csv("bootstrap_results_0_5.csv")
    results_80 = pd.read_csv("bootstrap_results_0_8.csv")
    calculate_doubling_times(results_50)
    calculate_doubling_times(results_80)
    time_horizons_50 = compute_time_horizons_1_0(paper_df, model_release_dates, success_rate=0.5)
    time_horizons_80 = compute_time_horizons_1_0(paper_df, model_release_dates, success_rate=0.8)
    plot_bootstrap_results(time_horizons_50, results_50, success_rate=0.5)
    plot_bootstrap_results(time_horizons_80, results_80, success_rate=0.8)
    plt.show()