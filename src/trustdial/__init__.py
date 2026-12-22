"""TrustDial: learning-augmented online conversion with tested guarantees."""

from .algorithms import (
    TWAP,
    FollowForecast,
    LinearBlendReservation,
    OneWayThreshold,
    ReservationPrice,
)
from .bounds import (
    one_way_consistency_lower_bound,
    sun_max_search_tradeoff,
    sun_one_way_tradeoff,
    linear_blend_robustness,
    max_search_ratio,
    one_way_trading_ratio,
    pareto_max_search_consistency_lower_bound,
)
from .core import Execution, OnlineAlgorithm, run
from .instances import (
    Instance,
    gbm_instance,
    gbm_path,
    inject_crash,
    rise_then_crash,
    rolling_windows,
)
from .data import Klines, download_klines, kline_urls, load_klines
from .predictors import (
    LastWindowMax, forecast_errors, previous_window_max, walk_forward_forecasts, window_features,
)
from .angelopoulos2024 import (
    AdaPO, Profile, ProfileAlgorithm, ProfileResult, is_feasible, profile_threshold,
    smallest_feasible, tolerance_profile,
)
from .sun2021 import SunMaxSearch, SunOneWay, sun_one_way_threshold
from .thresholds import PiecewiseThreshold, Segment, ThresholdAlgorithm
from .benchmark import RuleSpec, default_rules, run_benchmark, summarize
from .portfolio import (
    PortfolioRun, adversarial_rankings, buy_and_hold, constant_rebalanced, geometric_mean_benchmark,
    noisy_rankings, perfect_rankings, ram,
)

__version__ = "0.1.0"

__all__ = [
    "Execution", "OnlineAlgorithm", "run",
    "Instance", "rolling_windows", "inject_crash", "gbm_path", "gbm_instance", "rise_then_crash",
    "ReservationPrice", "FollowForecast", "LinearBlendReservation", "OneWayThreshold", "TWAP",
    "max_search_ratio", "one_way_trading_ratio", "linear_blend_robustness",
    "pareto_max_search_consistency_lower_bound",
    "previous_window_max", "LastWindowMax", "walk_forward_forecasts", "window_features", "forecast_errors",
    "Klines", "download_klines", "kline_urls", "load_klines",
    "sun_max_search_tradeoff", "sun_one_way_tradeoff", "one_way_consistency_lower_bound",
    "SunMaxSearch", "SunOneWay", "sun_one_way_threshold",
    "PiecewiseThreshold", "Segment", "ThresholdAlgorithm",
    "Profile", "ProfileResult", "ProfileAlgorithm", "AdaPO", "profile_threshold", "is_feasible",
    "smallest_feasible", "tolerance_profile",
    "RuleSpec", "default_rules", "run_benchmark", "summarize",
    "PortfolioRun", "ram", "buy_and_hold", "constant_rebalanced", "geometric_mean_benchmark",
    "perfect_rankings", "adversarial_rankings", "noisy_rankings",
]
