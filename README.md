# METR AI Time Horizons Replication

A from-scratch replication of METR's [Measuring AI Ability to Complete Long
Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)
time-horizon analysis. The data used in this repo and METR's code can be found at https://github.com/METR/eval-analysis-public.

The goals of this project are to gain a deeper understanding of METR's paper and the statistical methods used in it, and to practice implementing statistical analysis code in Python. Therefore, the majority of the code is hand-written and AI reviewed, with METR's paper and public repository serving as references.

<p align="center">
  <img src="images/time_horizon_bootstrap.png" alt="50% time horizon versus model release date, with trend line and bootstrap confidence intervals" width="100%">
</p>

<p align="center"><em>Error bars and the shaded region show 95% bootstrap confidence intervals for each model's time horizon and for the trend line.</em></p>

# How to run

Requires Python 3.10 or later. From the repo root:

```
pip install -e .
python results.py
pytest
```

`results.py` displays the plots below, except for the 80% time horizon plot, which is displayed by `bootstrap.py`. METR's data is downloaded automatically, so an internet connection is needed.

# Tasks and Task Weights

<p align="center">
  <img src="images/task_counts.png" alt="Histogram of the number of tasks in each human completion time range" width="600">
</p>

Human time measurements for tasks in the dataset range from about one second to 18.5 hours. Tasks are divided into task families and each task is weighted by the inverse square root of the number of tasks in each family since they are assumed to be only partially independent. Each task is run multiple times per model, and runs are weighted by the inverse total number of runs on their task and model. Weights are then rescaled so that the sum of weights for each model is 1.

```math
w_r = \frac{1}{N_{rm} \sqrt{N_T}}
```

```math
w_{\text{rescaled}} = \frac{w_r}{\sum_{r'} w_{r'}}
```

Where $N_{rm}$ is the number of runs of model m on the run's task and $N_T$ is the number of tasks in its family. The sum is over all the runs for the model to which a run belongs.

The recalculated weights used in this repo match METR's up to 7 decimal places.

# Individual Model Fits with Logistic Regression

<p align="center">
  <img src="images/model_fits.png" alt="Logistic fits of success rate against human task time for each of the 12 models" width="100%">
</p>

<p align="center"><em>Bars are weighted success rates per time range with ±2 standard error bars, and curves are the logistic fits.</em></p>

regression.py contains a LogisticRegression class, built in numpy which supports gradient descent and Newton's method (IRLS). Gradient descent takes steps based on the first derivative of the loss function at the evaluated point. Newton's method takes into account the second derivative of the loss function at the evaluated point to fit a parabola to it and steps to the bottom of the parabola. The LogisticRegression class uses backtracking to correct large Newton steps that would otherwise increase the loss in certain cases.

Newton steps are practical to compute for logistic regression since there are only two parameters, and fits using Newton's method generally converge much faster than those using gradient descent, so I use Newton's method by default in the rest of the repo.

To prevent fits from blowing up for certain models, METR adds an L2 penalty on the slope to the weighted cross-entropy loss function, which this implementation mimics.

# Plotting Time Horizons and Estimating Doubling Time

<p align="center">
  <img src="images/time_horizon_bootstrap_80.png" alt="80% time horizon versus model release date, with trend line and bootstrap confidence intervals" width="700">
</p>

trend.py plots each evaluated model with its release date on the x axis and the log base 2 of its time horizon on the y axis, which is computed using the logistic fits from regression.py.

bootstrap.py contains code to run a hierarchical resampling of task families, then tasks, then runs for each model. This hierarchical resampling is chosen over just resampling runs, since runs within the same task and tasks within the same family are assumed to not be completely independent, and this gives more information about the impact that the choices of tasks and task families have on the results.

The shaded region in the plots represents a pointwise 95% band (2.5th–97.5th percentiles) of the bootstrapped trend lines.

50% Time Horizon Doubling Time Results: 211 days (181-241 95% bootstrapped confidence interval)
80% Time Horizon Doubling Time Results: 217 days (177-267 95% bootstrapped confidence interval)

METR's original paper reports a 50% doubling time of 207 days (166-240) and an 80% doubling time of 204 days. The differences between the point estimates computed here and the ones in the paper are small relative to either confidence interval, and the main findings in the paper's discussion section hold up in these results: an exponential trend from 2019-2025 with a doubling time of approximately seven months for both 50% and 80% time horizons. I made an effort to mimic METR's implementation choices where possible e.g. using the same regularization constant during logistic regression, not renormalizing weights after bootstrapping, and skipping a model within a bootstrap replicate when its resampled runs are all failures, but small methodological differences may remain and the code in METR's public repo may not match the code used for the paper exactly. One example of this is the number of bootstrapping samples, which the paper states is 10,000, but the public repo sets at 1,000. 

Another contributor to the difference is a change in the underlying data. The data in METR's public repo has changed over time. For example, the snapshot released alongside the paper in March 2025 does not contain data for o3. Running this pipeline on it gives a 50% doubling time of 216 days, which is the same value we get by excluding o3 from the commit used in this repo, so changes to the data for other models over that time were likely minimal. Additionally, the data we have for o3 gives us a 50% time horizon of 92 minutes (with or without its SWAA runs), versus 110 minutes reported in the paper. That difference suggests that the publicly released run data is different from the data used in the paper.

# Task Success Rate Correlations

<p align="center">
  <img src="images/success_rate_correlation_matrix.png" alt="Heatmap of observed success rate correlations for every model pair" width="700">
</p>

<p align="center">
  <img src="images/excess_success_rate_correlation_matrix.png" alt="Heatmap of fractional excess success rate correlations for every model pair" width="700">
</p>

correlate.py contains code for calculating the Pearson correlation between the observed success rates and fractional excess success rates for each shared task for every model pair in the evaluated set.

Task success rates are positively correlated for every model pair, and success rates for models released close in time tend to be strongly correlated.

Fractional excess success rates ((observed - predicted) / predicted) are less strongly correlated, but still positively correlated on average, which suggests that there are factors beyond measured human task length that influence the difficulty of tasks for models in general.

Success rate matrix mean: 0.72 (0.69 excluding diagonal entries)
Fractional excess success rate matrix mean: 0.35 (0.29 excluding diagonal entries)

In section H.8 the original paper reports 0.71 for success rate and 0.38 for excess success rate. The values in METR's plots do not exclude the diagonal of the matrix, which must always equal 1. The small differences between METR's numbers and those reported here are likely explained by the same differences in the underlying data discussed previously.

The paper's correlation matrices have blank cells for GPT-2-o3 and davinci-002 (GPT-3)-o3 pairs. This appears to be because the original o3 data lacked SWAA runs, while GPT-2 and davinci-002 fail every non-SWAA task. This means that for every shared task within those pairs, the older model's success rate is always 0, so its variance is 0 and the Pearson correlation is undefined. Removing o3's SWAA runs from the data reproduces the blank cells in the plot and increases the excess mean to 0.36.

Interestingly, computing raw excess success rate correlations (just observed - predicted) instead of fractional excess success rate yields a mean of 0.38 (not excluding diagonal entries), which matches the paper exactly. METR's public repo contains code and plots for both fractional and raw success rates, and "excess success rate" is defined as the raw version in Figure 13's caption in Appendix G, and as the fractional version in H.8. Given that the reported value of 0.38 comes right after the fractional definition, I'm assuming that's what the paper is reporting, and my results matching the raw version are a coincidence resulting from the previously discussed changes in data. Either way, both ways of measuring excess success rate yield similar correlation results.