import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yaml
import requests

MODELS_IN_PAPER = ['GPT-2', 'davinci-002 (GPT-3)', 'gpt-3.5-turbo-instruct', 'GPT-4 0314', 'GPT-4 1106', 'GPT-4o', 'Claude 3.5 Sonnet (Old)', 'o1-preview', 'Claude 3.5 Sonnet (New)', 'o1', 'Claude 3.7 Sonnet', 'o3']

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

def plot_task_lengths(df):
    plt.figure()
    task_lengths = df.groupby('task_id')['human_minutes'].mean()
    plt.scatter(task_lengths.index, task_lengths.values)
    plt.yscale('log')
    plt.xlabel('task_id')
    plt.ylabel('Human minutes')
    plt.title('Task lengths scatter plot')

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
    df = time_horizon_1_0_data()
    plot_task_lengths(df)
    plt.show()