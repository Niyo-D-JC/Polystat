"""Polystat. Default random state: 102."""
from .common import DEFAULT_RANDOM_STATE,StatisticalSummary,save_model,load_model
from .features import (
    FeatureRecipe, HistoryFeatures, RobustPreprocessor, as_of, longitudinal_features,
    historical_count, safe_ratio,
)
from .diagnostics import DataDiagnostics,InferenceRegression,profile,kruskal_screen,categorical_associations,correlations,vif,elbow_features
from .scorecard import ChiMerge,Scorecard,grade_calibration,score_distribution,woe_table,bin_performance,regroup_modalities,binary_metrics,categorical_psi
from .survival import ComparablePairs,WeightedCox,CoxInference,PairwiseRanker,StableCox,KernelRanker,DiscreteHazard,MartingaleForest,BoostedSurvival,concordance,stratified_concordance,censor_ipcw
from .competition import (
    SurvivalConfig, StressScenario, RobustSurvivalExperiment, paired_bootstrap,
    paired_patient_bootstrap, survival_folds, empirical_percentile, prediction_frame,
)
from .domain import (
    GuardedDomainWeights, DomainBridge, domain_audit, validate_domain_bridge,
    effective_sample_size, quantile_align,
)
from .explain import grouped_permutation,partial_dependence,ale,native_importance,shap_values
from .dashboard import Dashboard,credit_dashboard,survival_dashboard
__version__="0.1.0"

from .partitions import DataPartitions
from .landmark import LandmarkFeatures
from .demo_data import credit_demo, credit_risk_demo, survival_demo, longitudinal_demo, market_demo, option_demo, portfolio_demo
from .credit import (
    PDModel, LGDModel, CCFModel, EADModel, CreditRiskModel, credit_metrics,
    default_target, default_rates, realized_ccf, ead_from_ccf, realized_lgd,
    workout_lgd, expected_loss, margin_of_conservatism, pd_calibration_plot,
    moc_plot, credit_loss_plot,
    ifrs9_stage, ifrs9_ecl, ECLResult, amortizing_ead,
    calibrate_ttc, ttc_to_pit, pit_to_ttc, MacroPDModel, rating_pairs, transition_matrix, transition_pd,
    ecl_plot, transition_plot, rwa_plot,
    project_workouts, downturn_lgd, irb_rwa, standardized_rwa, capital_summary, scenario_paths,
    HomogeneousClasses, ClassValidation, somers_d, somers_interval,
    class_validation_plot, stress_credit, stress_credit_paths,
)
from .esg import (
    ESGIndicator, CarbonFootprint, esg_snapshot, esg_scores, carbon_footprint,
    ClimateStress, ClimateSensitivity, climate_stress, damage_curve, physical_risk,
    climate_plot, esg_plot, esg_coverage, exceedance_aal,
    HazardResult, hazard_portfolio, collateral_stress,
)
from .visuals import (
    missingness, importance_plot, coefficient_plot, roc_pr_plot, bin_plot,
    stability_plot, survival_bootstrap_plot, stress_heatmap, ale_plot, km_by_risk,
)
from .market import (
    DISCLAIMER, MarketAnalysis, MarketDataError, MarketSnapshot, analyze_market,
    fetch_market, watch_market, serve_market, market_dashboard, add_market_section,
    market_indicators, market_plot, forecast_plot,
    stress_market,
)
from .yahoo import download_prices, option_chain
from .pricing import (
    Pricing, VolatilitySurface, compute_iv, black_scholes, greeks, implied_volatility,
    binomial_price, option_strategy, call_spread, butterfly_spread, monte_carlo, geometric_asian,
    finite_greeks, simulate_black_scholes, asian_option_monte_carlo, barrier_option,
    ExoticOptions, Optional_Excotic, MonteCarloResult, ZeroCurve, Zero_Coupons,
    nelson_siegel, fit_nelson_siegel,
    stress_option, stress_bond,
)
from .asset_management import (
    Allocation, Portfolio, Management, price_returns, historical_risk, IndexReplication,
    BacktestResult, backtest_portfolio, backtest_replication, replicate_index, tracking_error,
    optimize_esg, stress_portfolio,
)
from .finance_plots import (
    option_plot, volatility_plot, curve_plot, bond_sensitivity_plot,
    frontier_plot, allocation_plot, backtest_plot,
)
from .data import SQLSource, as_frame, aggregate, iter_batches, score_batches, streaming_metrics, to_backend
from .monitoring import (
    DomainReport, adversarial_validation, population_stability_index, covariate_shift, concept_drift,
)
from .uncertainty import (
    BootstrapResult, SplitConformal, bayesian_rate, bootstrap_interval, refit_uncertainty,
)
from .interpretation import interpret_test, interpret_tests, recommend_methods, local_explanation
from .benchmarking import AutoCompetition, StudyFold, validation_folds
from .attribution import Attribution, financial_attribution, ifrs9_attribution
from .validation import ModelValidation, ValidationResult
from .review import IndependentValidation
from .leakage import leakage_audit
from .selection import StableFeatureSelector
from .strategy import pareto_frontier
from .resampling import (
    PartitionUncertainty, binning_uncertainty, credit_uncertainty, scenario_uncertainty, selection_uncertainty,
)
from .inference import MultipleImputer, pool_imputations, QuantileRegression, BayesianRegression
from .conformal import ConditionalConformal, AdaptiveConformal
from .governance import WorkRegistry, data_fingerprint
from .scenarios import (
    StressResult, climate_accounts, climate_paths, contagion, factor_scenarios, reverse_stress,
    stress_book, stress_losses,
)
from .reporting import RiskReport
from .audit import (
    ModelAudit, AuditResult, BacktestRule, BacktestEngine, backtest_plot,
    Autocall, classify_priip, PRIIPSAudit, PRIIPSResult,
    inspect_sources, SourceReview, audit_dataiku,
)
from .progress import progress
from .imputation import DataImputer, ImputationStudy, compare_imputations, impute
from .discretization import Discretizer, BinValidation, BinStability
from .time_series import (
    TimeSeriesModel, VolatilityModel, series_diagnostics, residual_tests, cointegration_tests, time_series_study,
)
from .tasks import (
    TaskResult, run_task, task_catalog, transpositions,
    survival_to_ordinal, person_period, ordinal_thresholds, lagged_supervised,
)
from .starter import (
    StarterPlan, StarterSplit, MarketStudy, inspect_dataset, read_starter_data, starter_notebook,
    prepare_starter, starter_split, stability_audit, prepare_market, review_market,
    submission_frame, write_submission,
)
