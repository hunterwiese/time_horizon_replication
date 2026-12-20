from data import time_horizon_1_0_data, MODELS_IN_PAPER, run_weights, get_model_release_dates, paper_df_with_recomputed_weights
import pandas as pd
from trend import compute_time_horizons_1_0, plot_time_horizons, fit_trend_line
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
    
    df = pd.DataFrame(results)
    df.to_csv(output_filename, index=False)
    return df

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
        bootstrap_results = bootstrap(paper_df, model_release_dates, 10000, seed, success_rate=0.5, output_filename="bootstrap_results_0_5.csv")
        bootstrap_results = bootstrap(paper_df, model_release_dates, 10000, seed, success_rate=0.8, output_filename="bootstrap_results_0_8.csv")
    results_50 = pd.read_csv("bootstrap_results_0_5.csv")
    results_80 = pd.read_csv("bootstrap_results_0_8.csv")
    calculate_doubling_times(results_50)
    calculate_doubling_times(results_80)
    time_horizons = compute_time_horizons_1_0(paper_df, model_release_dates)
    plot_time_horizons(time_horizons)