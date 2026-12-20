from data import paper_df_with_recomputed_weights, get_model_release_dates
from trend import compute_time_horizons_1_0, plot_time_horizons
from bootstrap
from correlate import correlation_results

BOOTSTRAP_RESULTS_FILE = "bootstrap_results_0_5.csv"

def time_horizon_results()

def bootstrap_results()

def correlation_results()

if __name__ == '__main__':
    df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    time_horizons = compute_time_horizons_1_0(df, model_release_dates, success_rate=0.5)
    print(time_horizons.head())
    plot_time_horizons(time_horizons)
    correlation_results(df, model_release_dates)