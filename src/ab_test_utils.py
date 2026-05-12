"""Reusable utilities for A/B-style analysis in the Airbnb project."""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf


def _to_numeric_series(values: Iterable[float], name: str = "values") -> pd.Series:
    series = pd.Series(values, copy=False, dtype="float64", name=name).dropna()
    if series.empty:
        raise ValueError(f"{name} must contain at least one non-null numeric value.")
    return series


def cohens_d(treatment: Iterable[float], control: Iterable[float]) -> float:
    """Return Cohen's d for two independent groups."""
    treatment_series = _to_numeric_series(treatment, "treatment")
    control_series = _to_numeric_series(control, "control")

    if len(treatment_series) < 2 or len(control_series) < 2:
        raise ValueError("Both groups must contain at least two observations.")

    treatment_var = treatment_series.var(ddof=1)
    control_var = control_series.var(ddof=1)
    pooled_std = np.sqrt(
        (
            (len(treatment_series) - 1) * treatment_var
            + (len(control_series) - 1) * control_var
        )
        / (len(treatment_series) + len(control_series) - 2)
    )
    if pooled_std == 0:
        return 0.0
    return float((treatment_series.mean() - control_series.mean()) / pooled_std)


def bootstrap_ci(
    treatment: Iterable[float],
    control: Iterable[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    random_state: int | None = 42,
) -> dict[str, float]:
    """Bootstrap a confidence interval for the treatment-control statistic difference."""
    treatment_array = _to_numeric_series(treatment, "treatment").to_numpy()
    control_array = _to_numeric_series(control, "control").to_numpy()

    if not 0 < ci < 1:
        raise ValueError("ci must be between 0 and 1.")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")

    rng = np.random.default_rng(random_state)
    estimates = np.empty(n_bootstrap, dtype="float64")

    for i in range(n_bootstrap):
        treatment_sample = rng.choice(treatment_array, size=len(treatment_array), replace=True)
        control_sample = rng.choice(control_array, size=len(control_array), replace=True)
        estimates[i] = statistic(treatment_sample) - statistic(control_sample)

    alpha = 1 - ci
    lower = float(np.quantile(estimates, alpha / 2))
    upper = float(np.quantile(estimates, 1 - alpha / 2))

    return {
        "estimate": float(statistic(treatment_array) - statistic(control_array)),
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_mean": float(estimates.mean()),
    }


def run_ab_test(
    df: pd.DataFrame,
    metric_col: str,
    group_col: str,
    treatment_label: str,
    control_label: str,
    equal_var: bool = False,
) -> dict[str, float]:
    """Run a basic independent-groups A/B test summary."""
    subset = df.loc[df[group_col].isin([treatment_label, control_label]), [metric_col, group_col]].dropna()

    treatment = subset.loc[subset[group_col] == treatment_label, metric_col]
    control = subset.loc[subset[group_col] == control_label, metric_col]

    if treatment.empty or control.empty:
        raise ValueError("Both treatment and control groups must contain data.")

    t_stat, p_ttest = stats.ttest_ind(treatment, control, equal_var=equal_var, nan_policy="omit")
    u_stat, p_mannwhitney = stats.mannwhitneyu(
        treatment,
        control,
        alternative="two-sided",
    )

    treatment_mean = float(treatment.mean())
    control_mean = float(control.mean())
    absolute_lift = treatment_mean - control_mean
    relative_lift = np.nan if control_mean == 0 else absolute_lift / control_mean

    return {
        "n_treatment": int(treatment.shape[0]),
        "n_control": int(control.shape[0]),
        "mean_treatment": treatment_mean,
        "mean_control": control_mean,
        "absolute_lift": float(absolute_lift),
        "relative_lift": float(relative_lift) if pd.notna(relative_lift) else np.nan,
        "ttest_stat": float(t_stat),
        "ttest_pvalue": float(p_ttest),
        "mannwhitney_stat": float(u_stat),
        "mannwhitney_pvalue": float(p_mannwhitney),
        "cohens_d": float(cohens_d(treatment, control)),
    }


def cuped_adjustment(
    outcome: Iterable[float],
    covariate: Iterable[float],
) -> tuple[pd.Series, float]:
    """Apply CUPED adjustment using a pre-experiment covariate."""
    aligned = pd.DataFrame({"outcome": outcome, "covariate": covariate}, dtype="float64").dropna()
    if aligned.empty:
        raise ValueError("outcome and covariate must contain at least one paired non-null observation.")

    outcome_series = aligned["outcome"].reset_index(drop=True)
    covariate_series = aligned["covariate"].reset_index(drop=True)

    covariate_variance = covariate_series.var(ddof=1)
    if covariate_variance == 0:
        return outcome_series.copy(), 0.0

    theta = outcome_series.cov(covariate_series) / covariate_variance
    adjusted = outcome_series - theta * (covariate_series - covariate_series.mean())
    return adjusted, float(theta)


def benjamini_hochberg(p_values: Iterable[float], alpha: float = 0.05) -> pd.DataFrame:
    """Return Benjamini-Hochberg adjusted q-values and rejection flags."""
    pvals = pd.Series(list(p_values), dtype="float64", name="p_value")
    if pvals.empty:
        raise ValueError("p_values must contain at least one value.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    ranked = pvals.sort_values().reset_index()
    ranked.columns = ["original_index", "p_value"]
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["bh_critical_value"] = ranked["rank"] / len(ranked) * alpha
    ranked["q_value"] = ranked["p_value"] * len(ranked) / ranked["rank"]
    ranked["q_value"] = ranked["q_value"][::-1].cummin()[::-1].clip(upper=1.0)
    passing = ranked.loc[ranked["p_value"] <= ranked["bh_critical_value"], "rank"]
    max_reject_rank = int(passing.max()) if not passing.empty else 0
    ranked["reject_null"] = ranked["rank"] <= max_reject_rank
    return ranked.sort_values("original_index").reset_index(drop=True)


def fit_ols_treatment_effect(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    covariates: list[str] | None = None,
    cov_type: str | None = None,
) -> object:
    """Fit an OLS model for treatment effect estimation with optional controls."""
    covariates = covariates or []
    formula_terms = [treatment_col, *covariates]
    formula = f"{outcome_col} ~ {' + '.join(formula_terms)}"
    model = smf.ols(formula=formula, data=df, missing="drop")
    if cov_type:
        return model.fit(cov_type=cov_type)
    return model.fit()
