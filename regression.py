import numpy as np
import matplotlib.pyplot as plt
import time
from data import paper_df_with_recomputed_weights, bucketed_weighted_success_rates, logarithmic_bucket_edges, standard_errors, MODELS_IN_PAPER
from dataclasses import dataclass


def compute_success_prob(x, a, b):
    logits = a + b * np.log2(x)
    return np.exp(-np.logaddexp(0, -logits))

def compute_time_horizon(y, a, b):
    if (not 0 < y < 1):
        raise ValueError(f"Cannot compute time horizon for {y}. Please choose a value greater than 0 and less than 1.")
    return 2**((np.log(y/(1-y)) - a)/b)

def ConditionallyPrint(should_print, string):
    if should_print:
        print(string)

@dataclass
class LogisticFitResult:
    a: float
    b: float
    converged: bool
    n_iter: int
    grad_norm: float
    message: str
    single_class: int | None = None

class LogisticRegression:

    def __init__(self, x, y, weights, slope_penalty_factor=0.01, verbose=False):
        self.x = x
        self.y = y
        self.weights = weights
        self.a = 0
        self.b = 0
        self.lam = slope_penalty_factor
        self.verbose=verbose

    def compute_bce(self, a, b):
        logits = a + b * self.x
        return np.logaddexp(0, logits) - logits * self.y

    def weighted_bce(self, a, b):
        return np.sum(self.weights * self.compute_bce(a, b)) + (self.lam / 2) * b**2

    def predict(self, x):
        logits = self.a + self.b * x
        return np.exp(-np.logaddexp(0, -logits))

    def grad_a(self, y_pred):
        return np.sum(self.weights * (y_pred - self.y))

    def grad_b(self, y_pred):
        return (np.sum(self.weights * (y_pred - self.y) * self.x) + self.lam * self.b)

    def s(self, y_pred):
        return self.weights * y_pred*(1-y_pred)

    def H_aa(self, s):
        return np.sum(s)

    def H_ab(self, s):
        return np.sum(s*self.x)

    def H_bb(self, s):
        return np.sum(s*self.x**2) + self.lam

    def H_det(self, H_aa, H_ab, H_bb):
        return H_aa * H_bb - H_ab**2

    def update_a_newton(self, grad_a, grad_b, H_bb, H_ab, H_det):
        return -(H_bb*grad_a - H_ab*grad_b) / H_det

    def update_b_newton(self, grad_a, grad_b, H_aa, H_ab, H_det):
        return -(H_aa*grad_b - H_ab*grad_a) / H_det

    def backtrack(self, a_step, b_step, grad_a, grad_b):
        t = 1
        steps = 0
        a_t = self.a + t*a_step
        b_t = self.b + t*b_step
        current_loss = self.weighted_bce(self.a, self.b)
        threshold = 1e-4 * (grad_a*a_step + grad_b * b_step)
        new_loss = self.weighted_bce(a_t, b_t)
        while not np.isfinite(new_loss) or new_loss > current_loss + t * threshold:
            if steps >= 30:
                return None, None
            t = t/2
            steps += 1
            a_t = self.a + t*a_step
            b_t = self.b + t*b_step
            new_loss = self.weighted_bce(a_t, b_t)
        return a_t, b_t

    def fit_newton(self):
        start_time = time.perf_counter()
        ConditionallyPrint(self.verbose, f"Fitting with Newton's method\nStarting a: {self.a}\nStarting b: {self.b}")
        max_epochs = 1000
        epoch = 0
        converged = False
        message = "max_iter"
        grad_norm = float('nan')
        while epoch < max_epochs:
            y_pred = self.predict(self.x)
            grad_a = self.grad_a(y_pred)
            grad_b = self.grad_b(y_pred)
            grad_norm = abs(grad_a) + abs(grad_b)
            ConditionallyPrint(self.verbose, f"Epoch {epoch} grad_norm: {grad_norm}")
            if grad_norm < 2e-8:
                converged = True
                break
            s = self.s(y_pred)
            H_aa = self.H_aa(s)
            H_ab = self.H_ab(s)
            H_bb = self.H_bb(s)
            H_det = self.H_det(H_aa, H_ab, H_bb)
            if not np.isfinite(H_det) or H_det <= 1e-14:
                message = "singular_hessian"
                return LogisticFitResult(a=self.a, b=self.b, converged=converged, n_iter=epoch, grad_norm=grad_norm, message=message)
            a_step = self.update_a_newton(grad_a, grad_b, H_bb, H_ab, H_det)
            b_step = self.update_b_newton(grad_a, grad_b, H_aa, H_ab, H_det)
            if abs(a_step) + abs(b_step) < 1e-10:
                converged = True
                break
            backtracked_a, backtracked_b = self.backtrack(a_step, b_step, grad_a, grad_b)
            if backtracked_a is None:
                message = "line_search_failed"
                return LogisticFitResult(a=self.a, b=self.b, converged=converged, n_iter=epoch, grad_norm=grad_norm, message=message)
            self.a = backtracked_a
            self.b = backtracked_b
            epoch += 1

        elapsed = time.perf_counter() - start_time
        ConditionallyPrint(self.verbose, f"Training time: {elapsed:.2f} seconds")
        bce = self.weighted_bce(self.a, self.b)
        ConditionallyPrint(self.verbose, f"Final weighted bce: {bce}\nTotal epochs: {epoch}\nFinal a: {self.a}\nFinal b: {self.b}")
        if converged:
            message = "converged"
        return LogisticFitResult(a=self.a, b=self.b, converged=converged, n_iter=epoch, grad_norm=grad_norm, message=message)

    def fit_gd(self, learning_rate):
        start_time = time.perf_counter()
        ConditionallyPrint(self.verbose, f"Fitting with gradient descent\nStarting a: {self.a}\nStarting b: {self.b}")
        max_epochs = 10000000
        epoch = 0
        converged = False
        message = "max_iter"
        grad_norm = float('nan')
        while epoch < max_epochs:
            if epoch % 100000 == 0:
                bce = self.weighted_bce(self.a, self.b)
                ConditionallyPrint(self.verbose, f"Epoch {epoch} weighted bce: {bce}")
            y_pred = self.predict(self.x)
            grad_a = self.grad_a(y_pred)
            grad_b = self.grad_b(y_pred)
            self.a -= learning_rate * grad_a
            self.b -= learning_rate * grad_b
            epoch += 1
            grad_norm = abs(grad_a) + abs(grad_b)
            if grad_norm < 1e-8:
                converged = True
                break

        elapsed = time.perf_counter() - start_time
        ConditionallyPrint(self.verbose, f"Training time: {elapsed:.2f} seconds")
        bce = self.weighted_bce(self.a, self.b)
        ConditionallyPrint(self.verbose, f"Final weighted bce: {bce}\nTotal epochs: {epoch}\nFinal a: {self.a}\nFinal b: {self.b}")
        if converged:
            message = "converged"
        return LogisticFitResult(a=self.a, b=self.b, converged=converged, n_iter=epoch, grad_norm=grad_norm, message=message)

    def fit(self, method="newton", learning_rate = 1.0):
        if np.all(self.y == 0) or np.all(self.y == 1):
            return LogisticFitResult(a=self.a, b=self.b, converged=False, n_iter=0, grad_norm=float('nan'), message=f"Single class: all {int(self.y[0])}", single_class=int(self.y[0]))
        if method == "newton":
            return self.fit_newton()
        elif method == "gradient_descent":
            return self.fit_gd(learning_rate)
        else:
            raise ValueError(f"Fit method \"{method}\" is not supported. Plese choose \"newton\" or \"gradient_descent\".")

def centered_gd_logistic(x, y, weights, slope_penalty_factor, learning_rate):
    x_avg = np.sum(x*weights)
    x_c = x - x_avg
    logistic = LogisticRegression(x_c, y, weights, slope_penalty_factor)
    result = logistic.fit(method="gradient_descent", learning_rate=learning_rate)
    result.a = result.a - result.b*x_avg

    return result

def th_logistic_fit(model_data, fit_method="newton", slope_penalty_factor=0.01):
    x = model_data["human_minutes"].to_numpy(copy=True)
    y = model_data["score_binarized"].to_numpy(copy=True)
    x_log = np.log2(x)
    weights = model_data["recomputed_weight"].to_numpy(copy=True)
    
    result = None
    if fit_method == "newton":
        newton_logistic = LogisticRegression(x_log, y, weights, slope_penalty_factor)
        result = newton_logistic.fit()
    elif fit_method == "gradient_descent":
        result = centered_gd_logistic(x_log, y, weights, slope_penalty_factor, learning_rate=1.0)
    else:
        raise ValueError(f"Fit method \"{fit_method}\" is not supported. Plese choose \"newton\" or \"gradient_descent\".")
    return result

def time_horizon_from_logistic(logistic_fit, time_horizon):
    return compute_time_horizon(time_horizon, logistic_fit.a, logistic_fit.b)

def plot_th_fit(model_df, result, title, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    x_min = model_df["human_minutes"].min()
    x_max = model_df["human_minutes"].max()    
    grid_minutes = np.logspace(np.log10(x_min), np.log10(x_max), 400)
    ax.set_title(title)
    rates = bucketed_weighted_success_rates(model_df)
    weights = model_df["recomputed_weight"].to_numpy(copy=True)
    errors = 2 * standard_errors(rates.to_numpy(), weights)
    ax.set_xscale("log")
    ax.bar(logarithmic_bucket_edges[:-1], rates, yerr=errors, width=np.diff(logarithmic_bucket_edges), align="edge", alpha=0.3)
    if result.converged:
         ax.plot(grid_minutes, compute_success_prob(grid_minutes, result.a, result.b))
    return ax

def all_regresion_results(df):
    fig, axes = plt.subplots(
        3,
        4,
        figsize=(18, 12),
        sharex=True,
        sharey=True,  # Optional: keeps scales aligned across models
        constrained_layout=True,  # Prevents titles and tick labels from overlapping
    )

    for alias, ax in zip(MODELS_IN_PAPER, axes.flat):
        model_df = df[df["alias"] == alias]
        result = th_logistic_fit(model_df)
        plot_th_fit(model_df, result, alias, ax=ax)

    for ax in axes.flat[len(MODELS_IN_PAPER) :]:
        ax.set_visible(False)

def compare_regression_runtimes(df):
    
    for alias in MODELS_IN_PAPER:
        model_df = df[df["alias"] == alias]
        result = th_logistic_fit(model_df)


if __name__ == "__main__":
    df = paper_df_with_recomputed_weights()
    model_df = df[df["alias"] == "Claude 3.7 Sonnet"]
    result = th_logistic_fit(model_df)
    plot_th_fit(model_df, result, "Claude 3.7 Sonnet")
    plt.show()