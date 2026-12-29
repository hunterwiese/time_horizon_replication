from data import paper_df_with_recomputed_weights, get_model_release_dates, plot_bucketed_data, bucketed_task_counts
from trend import compute_time_horizons_1_0
from bootstrap import plot_bootstrap_results
from regression import all_regression_results
from correlate import correlation_results
import matplotlib.pyplot as plt
import pandas as pd

BOOTSTRAP_RESULTS_FILE = "bootstrap_results_0_5.csv"

if __name__ == '__main__':
    df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    time_horizons = compute_time_horizons_1_0(df, model_release_dates)
    bootstrap_results_50 = pd.read_csv(BOOTSTRAP_RESULTS_FILE)

    plot_bucketed_data(df, bucketed_task_counts(df), "Task Counts")
    all_regression_results(df)
    plot_bootstrap_results(time_horizons, bootstrap_results_50, success_rate=0.5)
    correlation_results(df, model_release_dates)
    plt.show()