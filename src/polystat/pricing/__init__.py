"""Reusable pricing functions for equity derivatives and fixed income."""
from .vanilla import (
    black_scholes, greeks, implied_volatility, binomial_price, option_strategy,
    call_spread, butterfly_spread,
)
from .chains import Pricing, VolatilitySurface, compute_iv
from .simulation import (
    ExoticOptions, Optional_Excotic, MonteCarloResult, monte_carlo, geometric_asian,
    simulate_black_scholes, asian_option_monte_carlo, barrier_option, finite_greeks,
)
from .rates import ZeroCurve, Zero_Coupons, nelson_siegel, fit_nelson_siegel
from .climate import stress_bond, stress_option
