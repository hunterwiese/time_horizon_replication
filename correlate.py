import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from trend import ols_fit
from data import paper_df_with_recomputed_weights, get_model_release_dates
from regression import compute_success_prob, th_logistic_fit

def off_diagonal_mean(matrix):
    assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1], f"Input must be an nxn matrix. Input dims: {matrix.shape}"
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return np.nanmean(matrix[mask])    

def standard_deviation(x):
    return np.sqrt(np.sum((x-np.mean(x))**2)/x.size)

def pearson_correlation_from_ols(x, y):
    best_fit_m, _ = ols_fit(x,y)
    return best_fit_m*standard_deviation(x)/standard_deviation(y)

def pearson_correlation(x, y):
    x_dev = x - x.mean()
    y_dev = y - y.mean()
    denom = np.sqrt(np.sum(x_dev**2) * np.sum(y_dev**2))
    return np.nan if denom == 0 else np.sum(x_dev*y_dev) / denom


def correlation_inputs_struct(df):
    model_dfs = {}
    for alias, model_df in df.groupby("alias"):
        model_dfs[alias] = model_df.groupby("task_id").agg(
        success_rate=("score_binarized", "mean"),
        human_minutes=("human_minutes", "first"),
        )
        model_fit = th_logistic_fit(model_df)
        s_observed = model_dfs[alias]["success_rate"]
        s_predicted = compute_success_prob(model_dfs[alias]["human_minutes"], model_fit.a, model_fit.b)
        model_dfs[alias]["excess_success_rate"] = (s_observed - s_predicted) / s_predicted

    return model_dfs

def compute_correlation_entries(corr_input_a, corr_input_b):
    merged_df = pd.merge(corr_input_a, corr_input_b, on="task_id", suffixes=("_a", "_b"))
    success_rate_corr =  pearson_correlation(merged_df["success_rate_a"].to_numpy(copy=True), merged_df["success_rate_b"].to_numpy(copy=True))
    excess_success_rate_corr = pearson_correlation(merged_df["excess_success_rate_a"].to_numpy(copy=True), merged_df["excess_success_rate_b"].to_numpy(copy=True))
    return success_rate_corr, excess_success_rate_corr

def plot_correlation_matrix(matrix, labels, title):
    fig, ax = plt.subplots()
    heatmap = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)

    rows, cols = matrix.shape
    ax.set_xticks(range(cols))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(rows))
    ax.set_yticklabels(labels)
    ax.set_title(title)

    for row in range(rows):
        for col in range(cols):
            value = matrix[row, col]
            text_color = "white" if abs(value) > 0.5 else "black"
            ax.text(
                col, row, f"{value:.2f}",
                ha="center", va="center",
                color=text_color,
            )

    fig.colorbar(heatmap, ax=ax, label="Correlation")
    fig.tight_layout()

def correlation_results(df, model_release_dates):
    correlation_inputs_dict = correlation_inputs_struct(paper_df)
    correlation_inputs_dict = dict(sorted(correlation_inputs_dict.items(), key=lambda item: model_release_dates[item[0]]))
    corr_input_list = [corr_input for _, corr_input in correlation_inputs_dict.items()]
    aliases = [alias for alias, _ in correlation_inputs_dict.items()]
    num_models = len(aliases)
    sr_correlation_matrix = np.identity(num_models)
    excess_sr_correlation_matrix = np.identity(num_models)
    for i in range(num_models):
        for j in range(i+1, num_models):
            corr, excess_corr = compute_correlation_entries(corr_input_list[i], corr_input_list[j])
            sr_correlation_matrix[i,j] = corr
            sr_correlation_matrix[j,i] = corr
            excess_sr_correlation_matrix[i,j] = excess_corr
            excess_sr_correlation_matrix[j,i] = excess_corr
    
    plot_correlation_matrix(sr_correlation_matrix, aliases, "Correlation of Observed Success Rates Between Agents")
    plot_correlation_matrix(excess_sr_correlation_matrix, aliases, "Correlation of Fractional Excess Success Rates Between Agents")
    print(f"Correlation of Observed Success Rates Between Agents mean: {np.nanmean(sr_correlation_matrix)} Off-diagonal mean: {off_diagonal_mean(sr_correlation_matrix)}")
    print(f"Correlation of Fractional Excess Success Rates Between Agents mean: {np.nanmean(excess_sr_correlation_matrix)} Off-diagonal mean: {off_diagonal_mean(excess_sr_correlation_matrix)}")

if __name__ == "__main__":
    paper_df = paper_df_with_recomputed_weights()
    model_release_dates = get_model_release_dates()
    correlation_results(paper_df, model_release_dates)
    plt.show()