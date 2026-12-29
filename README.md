# METR AI Time Horizons Replication

A from-scratch replication of METR's [Measuring AI Ability to Complete Long
Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)
time-horizon analysis. The data used in this repo and METR's code can be found at https://github.com/METR/eval-analysis-public.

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

Human time measurements for tasks in the dataset range from about one second to 18.5 hours. Tasks are divided into task families and each task is weighted by the inverse square root of the number of tasks in each family since they are assumed to be only partially independent. Each task is run multiple times per model, and runs are weighted by the inverse total number of runs on their task and model. Weights are then rescaled such that the sum of weights for each model is 1.

```math
w_r = \frac{1}{N_{rm} \sqrt{N_T}}
```

```math
w_{\text{rescaled}} = \frac{w_r}{\sum_{r'} w_{r'}}
```

where the sum is over all the runs for the model to which a run belongs.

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
  <img src="images/time_horizon_bootstrap.png" alt="50% time horizon versus model release date, with trend line and bootstrap confidence intervals" width="700">
</p>

<p align="center">
  <img src="images/time_horizon_bootstrap_80.png" alt="80% time horizon versus model release date, with trend line and bootstrap confidence intervals" width="700">
</p>

trend.py plots each evaluated model with its release date on the x axis and the log base 2 of its time horizon on the y axis, which is computed using the logistic fits from regression.py.

bootstrap.py contains code to run a hierarchical resampling of task families, then tasks, then runs for each model. This hierarchical resampling is chosen over just resampling runs, since runs within the same task and tasks within the same family are assumed to not be completely independent, and this gives more information about the impact that the choices of tasks and task families have on the results.

# Task Success Rate Correlations

<p align="center">
  <img src="images/success_rate_correlation_matrix.png" alt="Heatmap of observed success rate correlations for every model pair" width="700">
</p>

<p align="center">
  <img src="images/excess_success_rate_correlation_matrix.png" alt="Heatmap of fractional excess success rate correlations for every model pair" width="700">
</p>

correlate.py contains code for calculating the Pearson Correlation between the observed success rates and fractional excess success rates for each shared task for every model pair in the evaluated set.

Task success rates are positively correlated for every model pair, and success rates for models released close in time tend to be strongly correlated.

Excess fractional success rates ((observed - predicted) / predicted) are less strongly correlated, but still positively correlated on average, which suggests that there are factors beyond measured human task length that influence the difficulty of tasks for models in general.