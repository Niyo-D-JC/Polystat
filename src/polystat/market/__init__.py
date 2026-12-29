"""Statistical market research. No investment advice."""
from .analysis import DISCLAIMER, MarketAnalysis, analyze_market, market_indicators
from .feeds import MarketDataError, MarketSnapshot, fetch_market, watch_market
from .report import add_market_section, forecast_plot, market_dashboard, market_plot
from .live import serve_market
from .climate import stress_market
