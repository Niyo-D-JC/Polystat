"""Polystat. Public components are imported on first use. Default random state: 102."""
from importlib import import_module as _import_module

# Reserve the public context manager before other imports can bind its module here.
from .progress import progress

__version__="0.1.1"


_MODULES = {
    "acceleration": ("configure", "get_config", "use_engine", "acceleration_log", "available_engines",
                     "EngineUnavailable", "matmul"),
    "execution": ("Lazy", "lazy", "defer", "collect", "explain_plan",),
    "query": ("LazyFrame", "scan", "col",),
    "common": ("DEFAULT_RANDOM_STATE", "StatisticalSummary", "save_model", "load_model",),
    "features": (
        "FeatureRecipe", "HistoryFeatures", "RobustPreprocessor", "as_of", "longitudinal_features",
        "historical_count", "safe_ratio",
    ),
    "diagnostics": (
        "DataDiagnostics", "InferenceRegression", "profile", "kruskal_screen",
        "categorical_associations", "correlations", "vif", "elbow_features",
    ),
    "scorecard": (
        "ChiMerge", "Scorecard", "grade_calibration", "score_distribution", "woe_table",
        "bin_performance", "regroup_modalities", "binary_metrics", "categorical_psi",
    ),
    "survival": (
        "ComparablePairs", "WeightedCox", "CoxInference", "PairwiseRanker", "StableCox",
        "KernelRanker", "DiscreteHazard", "MartingaleForest", "BoostedSurvival", "concordance",
        "stratified_concordance", "censor_ipcw",
    ),
    "competition": (
        "CompetitionFeatures", "join_lookup", "ordered_features", "CompetitionPipeline",
        "align_predictions", "blend_predictions", "masked_item_examples",
        "CandidateStacker", "MaskedItemRecommender",
        "SurvivalConfig", "StressScenario", "RobustSurvivalExperiment", "paired_bootstrap",
        "paired_patient_bootstrap", "survival_folds", "empirical_percentile", "prediction_frame",
    ),
    "domain": (
        "GuardedDomainWeights", "DomainBridge", "domain_audit", "validate_domain_bridge",
        "effective_sample_size", "quantile_align",
    ),
    "explain": ("grouped_permutation", "partial_dependence", "ale", "native_importance", "shap_values",),
    "dashboard": ("Dashboard", "credit_dashboard", "survival_dashboard",),
    "partitions": ("DataPartitions",),
    "landmark": ("LandmarkFeatures",),
    "demo_data": (
        "credit_demo", "credit_risk_demo", "survival_demo", "longitudinal_demo", "market_demo",
        "option_demo", "portfolio_demo",
    ),
    "credit": (
        "PDModel", "LGDModel", "CCFModel", "EADModel", "CreditRiskModel", "credit_metrics",
        "default_target", "default_rates", "realized_ccf", "ead_from_ccf", "realized_lgd",
        "workout_lgd", "expected_loss", "margin_of_conservatism", "pd_calibration_plot", "moc_plot",
        "credit_loss_plot", "ifrs9_stage", "ifrs9_ecl", "ECLResult", "amortizing_ead", "calibrate_ttc",
        "ttc_to_pit", "pit_to_ttc", "MacroPDModel", "rating_pairs", "transition_matrix",
        "transition_pd", "ecl_plot", "transition_plot", "rwa_plot", "project_workouts", "downturn_lgd",
        "irb_rwa", "standardized_rwa", "capital_summary", "scenario_paths", "HomogeneousClasses",
        "ClassValidation", "somers_d", "somers_interval", "class_validation_plot", "stress_credit",
        "stress_credit_paths",
    ),
    "esg": (
        "ESGIndicator", "CarbonFootprint", "esg_snapshot", "esg_scores", "carbon_footprint",
        "ClimateStress", "ClimateSensitivity", "climate_stress", "damage_curve", "physical_risk",
        "climate_plot", "esg_plot", "esg_coverage", "exceedance_aal", "HazardResult",
        "hazard_portfolio", "collateral_stress",
    ),
    "visuals": (
        "missingness", "importance_plot", "coefficient_plot", "roc_pr_plot", "bin_plot",
        "stability_plot", "survival_bootstrap_plot", "stress_heatmap", "ale_plot", "km_by_risk",
    ),
    "market": (
        "DISCLAIMER", "MarketAnalysis", "MarketDataError", "MarketSnapshot", "analyze_market",
        "fetch_market", "watch_market", "serve_market", "market_dashboard", "add_market_section",
        "market_indicators", "market_plot", "forecast_plot", "stress_market",
    ),
    "yahoo": ("download_prices", "option_chain",),
    "pricing": (
        "Pricing", "VolatilitySurface", "compute_iv", "black_scholes", "greeks", "implied_volatility",
        "binomial_price", "option_strategy", "call_spread", "butterfly_spread", "monte_carlo",
        "geometric_asian", "finite_greeks", "simulate_black_scholes", "asian_option_monte_carlo",
        "barrier_option", "ExoticOptions", "Optional_Excotic", "MonteCarloResult", "ZeroCurve",
        "Zero_Coupons", "nelson_siegel", "fit_nelson_siegel", "stress_option", "stress_bond",
    ),
    "asset_management": (
        "Allocation", "Portfolio", "Management", "price_returns", "historical_risk",
        "IndexReplication", "BacktestResult", "backtest_portfolio", "backtest_replication",
        "replicate_index", "tracking_error", "optimize_esg", "stress_portfolio",
    ),
    "finance_plots": (
        "option_plot", "volatility_plot", "curve_plot", "bond_sensitivity_plot", "frontier_plot",
        "allocation_plot", "backtest_plot",
    ),
    "data": (
        "SQLSource", "as_frame", "aggregate", "iter_batches", "score_batches", "streaming_metrics",
        "to_backend",
    ),
    "monitoring": (
        "DomainReport", "adversarial_validation", "population_stability_index", "covariate_shift",
        "concept_drift",
    ),
    "uncertainty": (
        "BootstrapResult", "SplitConformal", "bayesian_rate", "bootstrap_interval",
        "refit_uncertainty",
    ),
    "interpretation": ("interpret_test", "interpret_tests", "recommend_methods", "local_explanation",),
    "benchmarking": ("AutoCompetition", "StudyFold", "validation_folds",),
    "attribution": ("Attribution", "financial_attribution", "ifrs9_attribution",),
    "validation": ("ModelValidation", "ValidationResult",),
    "review": ("IndependentValidation",),
    "leakage": ("leakage_audit",),
    "selection": ("StableFeatureSelector",),
    "strategy": ("pareto_frontier",),
    "resampling": (
        "PartitionUncertainty", "binning_uncertainty", "credit_uncertainty", "scenario_uncertainty",
        "selection_uncertainty",
    ),
    "inference": ("MultipleImputer", "pool_imputations", "QuantileRegression", "BayesianRegression",),
    "conformal": ("ConditionalConformal", "AdaptiveConformal",),
    "governance": ("WorkRegistry", "data_fingerprint",),
    "scenarios": (
        "StressResult", "climate_accounts", "climate_paths", "contagion", "factor_scenarios",
        "reverse_stress", "stress_book", "stress_losses",
    ),
    "reporting": ("RiskReport",),
    "audit": (
        "ModelAudit", "AuditResult", "BacktestRule", "BacktestEngine", "backtest_plot", "Autocall",
        "classify_priip", "PRIIPSAudit", "PRIIPSResult", "PRIIPSPlan", "inspect_sources",
        "SourceReview", "audit_dataiku",
    ),
    "imputation": ("DataImputer", "ImputationStudy", "compare_imputations", "impute",),
    "discretization": ("Discretizer", "BinValidation", "BinStability",),
    "time_series": (
        "TimeSeriesModel", "VolatilityModel", "series_diagnostics", "residual_tests",
        "cointegration_tests", "time_series_study",
    ),
    "tasks": (
        "TaskResult", "run_task", "task_catalog", "transpositions", "survival_to_ordinal",
        "person_period", "ordinal_thresholds", "lagged_supervised",
    ),
    "starter": (
        "StarterPlan", "StarterSplit", "MarketStudy", "inspect_dataset", "read_starter_data",
        "starter_notebook", "prepare_starter", "starter_split", "stability_audit", "prepare_market",
        "review_market", "submission_frame", "write_submission",
    ),
}
_EXPORTS = {symbol: module for module,symbols in _MODULES.items() for symbol in symbols}
__all__ = ["progress",*_EXPORTS,*_MODULES]


def __getattr__(name):
    """Import the owning module once, retaining the original class or function identity.

    Parameters
    ----------
    name : str
        Public attribute requested from the package namespace.
    """
    if name in _EXPORTS:
        module = _import_module("."+_EXPORTS[name],__name__)
        value = getattr(module,name)
    elif name in _MODULES:
        value = _import_module("."+name,__name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    """Expose the complete API for discovery without importing numerical dependencies."""
    return sorted(set(globals()).union(__all__))
