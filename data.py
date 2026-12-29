import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yaml
import requests

MODELS_IN_PAPER = ['GPT-2', 'davinci-002 (GPT-3)', 'gpt-3.5-turbo-instruct', 'GPT-4 0314', 'GPT-4 1106', 'GPT-4o', 'Claude 3.5 Sonnet (Old)', 'o1-preview', 'Claude 3.5 Sonnet (New)', 'o1', 'Claude 3.7 Sonnet', 'o3']


logarithmic_bucket_edges = np.array(
    [
        1 / 60,
        2 / 60,
        4 / 60,
        8 / 60,
        15 / 60,
        30 / 60,
        1,
        2,
        4,
        8,
        15,
        30,
        60,
        2 * 60,
        4 * 60,
        8 * 60,
        16 * 60,
    ]
)

bucket_edge_labels = ["1 sec", "2 sec", "4 sec", "8 sec", "15 sec", "30 sec", "1 min", "2 min", "4 min", "8 min", "15 min", "30 min", "1 hr", "2 hrs", "4 hrs", "8 hrs", "16 hrs"]

def time_horizon_1_0_data():
    return pd.read_json("https://raw.githubusercontent.com/METR/eval-analysis-public/refs/heads/main/reports/time-horizon-1-0/data/raw/runs.jsonl", lines=True)

def time_horizon_1_1_data():
    return pd.read_json("https://github.com/METR/eval-analysis-public/blob/main/reports/time-horizon-1-1/data/raw/runs.jsonl", lines=True)

def get_model_release_dates():
    url = "https://raw.githubusercontent.com/METR/eval-analysis-public/refs/heads/main/data/external/release_dates.yaml"
    response = requests.get(url)
    response.raise_for_status()
    release_dates_dict = yaml.safe_load(response.text)
    return release_dates_dict["date"]

def log_bucketed_tasks(df):
    df['log_minutes_bin'] = pd.cut(df['human_minutes'], bins=logarithmic_bucket_edges, right=False)
    df['weighted_binary_success'] = df["score_binarized"] * df["recomputed_weight"]
    return df.groupby('log_minutes_bin', observed=False)

def bucketed_task_counts(df):
    return log_bucketed_tasks(df)["task_id"].nunique()

def standard_errors(rates, weights):
    n_eff = np.sum(weights)**2/np.sum(weights**2)
    return np.sqrt(rates*(1-rates)/n_eff)

def bucketed_weighted_success_rates(df):
    return log_bucketed_tasks(df)["weighted_binary_success"].sum() / log_bucketed_tasks(df)["recomputed_weight"].sum()

def plot_task_lengths(df):
    counts = bucketed_task_counts(df)
    x = np.arange(len(counts))
    fig, ax = plt.subplots()
    ax.bar(
        x,
        counts.to_numpy(),
        width=1.0,
        align='edge',
        edgecolor='black'
    )

    ax.set_xticks(np.arange(len(logarithmic_bucket_edges)))
    ax.set_xticklabels([f'{edge:g}' for edge in logarithmic_bucket_edges.round(2)])
    ax.set_xlabel('Human minutes')
    ax.set_ylabel('Task Count')
    ax.set_title('Task Counts per Time Range')

def plot_bucketed_data(df, bar_heights, y_label):
    counts = bucketed_weighted_success_rates(df)
    x = np.arange(len(bar_heights))
    fig, ax = plt.subplots()
    ax.bar(
        x,
        bar_heights.to_numpy(),
        width=1.0,
        align='edge',
        edgecolor='black'
    )

    ax.set_xticks(np.arange(len(logarithmic_bucket_edges)))
    ax.set_xticklabels(bucket_edge_labels, rotation=45, ha='right')
    ax.set_xlabel('Human task time')
    ax.set_ylabel(y_label)
    if pd.api.types.is_integer_dtype(bar_heights):
        ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title(f'{y_label} per Time Range')

def run_weights(df):
    runs_per_task = df.groupby(["alias", "task_id"])["run_id"].transform("nunique")
    tasks_per_family = df.groupby(["alias", "task_family"])["task_id"].transform("nunique")
    raw_weights = 1 / (runs_per_task * np.sqrt(tasks_per_family))
    return raw_weights / raw_weights.groupby(df["alias"]).transform("sum")

def paper_df_with_recomputed_weights():
    df = time_horizon_1_0_data()
    paper_df = df.loc[df['alias'].isin(MODELS_IN_PAPER)].reset_index(drop=True)
    paper_df["recomputed_weight"] = run_weights(paper_df)
    return paper_df

if __name__ == "__main__":
    df = paper_df_with_recomputed_weights()
    plot_bucketed_data(df, bucketed_task_counts(df), "Task Counts")
    plot_bucketed_data(df, bucketed_weighted_success_rates(df), "Weighted Success Rates")
    plt.show()