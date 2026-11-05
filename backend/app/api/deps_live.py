"""Process-wide LiveOptimizationService (one background QAOA worker, shared by all requests)."""
from functools import lru_cache

from app.application.optimization.live_optimization_service import LiveOptimizationService
from app.quantum.qaoa_grid_optimizer import QAOAGridOptimizer


@lru_cache(maxsize=1)
def get_live_optimization_service() -> LiveOptimizationService:
    # Same optimizer settings the QAOA tab's run endpoint uses; 100 MW battery matches the UI default.
    return LiveOptimizationService(QAOAGridOptimizer(), battery_power_rating_mw=100.0)