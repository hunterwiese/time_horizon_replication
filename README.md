# time_horizon_replication

A from-scratch replication of METR's [Measuring AI Ability to Complete Long
Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)
time-horizon analysis. The data used in this repo and METR's code can be found at https://github.com/METR/eval-analysis-public.



# Tasks and Task Weights

![Task Counts Per Time Range](images/task_counts_per_time_range.png)

Human time measurements for tasks in the dataset range from one second to 16 hours. Tasks are divided into task families and each task is weighted by the inverse square of the number of tasks in each family since they are assumed to be only partially independent. Each task is run multiple times per model, and runs are weighted by the inverse total number of runs on its task and model. Weights are then rescaled such that the sum of weights for each model is 1.

w_r = 1 / N_rm * sqrt(N_T)

w_rescaled = w_run / sum(w_run) where the sum is over all the runs for a the model to which a run belongs.

The recalculated weights in this report


# Individual Model Fits with Logistic Regression

![Model Fits](images/model_fits.png)

regression.py contains a LogisticRegression class, built in numpy which supports grandient descent and Newton's method. Newton's method takes into account the second derivative of the loss function at the point being evaluated to fit a parabola to it and steps to the bottom of the parabola. Gradient descent only takes into account the first derivative. Using Newton's method, the logistic fits for the 12 models evaluated here converge {FILL THIS IN}x faster.

# Plotting Time Horizons and Estimating Doubling Time

trend.py plots each evaluated model with its release date on the x axis and the log base 2 of its time horizon on the y ax, which is computed using the logistic fits from regression.py.

bootstrap.py contains code to run a hierarchical resampling of task families, then tasks, then runs for each model. This hierarchical resampling is chosen over just resampling runs since runs within the same task and tasks within the same run are assumed to not be completely independent, and this gives more information about the impact that the choices of task and task family have on the results.

# Task Success Rate Correlations

![Success Rate Correlations](images/success_rate_correlation_matrix.png)
![Excess Success Rate Correlations](images/excess_success_rate_correlation_matrix.png)

correlate.py contains code for calculating the Pearson Correlation between the observed success rates and fractional excess success rates for each shared task for every model pair in the evaluated set.

Task success rates are positively correlated for every model pair, and success rates for models released close in time tend to be strongly correlated.

Excess fractional success rates ((observed - predicted) / predicted) are less strongly correlated, but still positively correlated on average, which suggests that there are factors beyond measured human task length that influence the difficulty of tasks for models in general.