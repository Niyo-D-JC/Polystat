"""Polystat. Default random state: 102."""
from .common import DEFAULT_RANDOM_STATE,StatisticalSummary,save_model,load_model
from .features import FeatureRecipe,HistoryFeatures,RobustPreprocessor,longitudinal_features,historical_count,safe_ratio
from .diagnostics import DataDiagnostics,InferenceRegression,profile,kruskal_screen,categorical_associations,correlations,vif,elbow_features
from .scorecard import ChiMerge,Scorecard,grade_calibration,score_distribution,woe_table,bin_performance,regroup_modalities,binary_metrics,categorical_psi
from .survival import ComparablePairs,WeightedCox,CoxInference,PairwiseRanker,StableCox,KernelRanker,DiscreteHazard,MartingaleForest,BoostedSurvival,concordance,stratified_concordance,censor_ipcw
from .competition import SurvivalConfig,StressScenario,RobustSurvivalExperiment,paired_patient_bootstrap
from .domain import GuardedDomainWeights,DomainBridge,domain_audit,validate_domain_bridge
from .explain import grouped_permutation,partial_dependence,ale,native_importance,shap_values
from .dashboard import Dashboard,credit_dashboard,survival_dashboard
__version__="0.3.0"

from .partitions import DataPartitions
from .presets import NovartisCompetition, NovartisFeatureBuilder, synthetic_novartis
from .demo_data import credit_demo, survival_demo, longitudinal_demo, market_demo
from .visuals import (
    missingness, importance_plot, coefficient_plot, roc_pr_plot, bin_plot,
    stability_plot, survival_bootstrap_plot, stress_heatmap, ale_plot, km_by_risk,
)
from .market import (
    DISCLAIMER, MarketAnalysis, MarketDataError, MarketSnapshot, analyze_market,
    fetch_market, watch_market, serve_market, market_dashboard, add_market_section,
    market_indicators, market_plot, forecast_plot,
)
