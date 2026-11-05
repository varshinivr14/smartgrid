"""
Dashboard aggregation endpoint (National Overview). EVERYTHING shown is computed live from the current data:

  * forecast     - next-day forecast from the newest day with a full 14-day window (v2 models)
  * optimization - QAOA dispatch of THAT forecast, from LiveOptimizationService (background worker, in memory)

optimization_history is no longer read here (it holds whatever was last run, possibly on old demand).
forecast_history keeps an audit trail only: one row per (city, as-of day, model version).
While a city's optimization is still computing, its metrics are null and `optimization_status` says "running";
the frontend refreshes every few minutes and shows the numbers once they are ready.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_session
from app.api.deps_forecast import get_forecast_use_case, get_forecaster
from app.api.deps_live import get_live_optimization_service
from app.application.forecasting.exceptions import (
    ForecastUnavailableError,
    InsufficientForecastHistoryError,
    UnknownCityError,
)
from app.application.forecasting.forecast_city_load_use_case import (
    ForecastCityLoadInput,
    ForecastCityLoadUseCase,
)
from app.core.rbac import require_any_authenticated_role
from app.infrastructure.repositories.city_repository import CityRepository
from app.infrastructure.repositories.forecast_repository import ForecastRepository
from app.ml.interfaces import ForecastHorizon
from app.ml.preprocessing import InsufficientHistoryError
from app.schemas.dashboard_schemas import CityOverview, NationalOverview

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _renewable_pct(decoded: dict) -> float:
    renewable = decoded.get("hydro_mw", 0) + decoded.get("wind_mw", 0) + decoded.get("solar_mw", 0)
    total = decoded.get("total_supply_mw", 0)
    if total <= 0:
        return 0.0
    return round(100 * renewable / total, 2)


def _build_alerts(city_name: str, has_forecast: bool, opt) -> list[str]:
    if not has_forecast:
        return [f"{city_name}: no forecast available (data gap or missing model), so no live optimization"]
    if opt is None or opt.status == "running":
        return []                                   # still computing: shown as a pending count, not an alert
    if opt.status == "failed":
        return [f"{city_name}: live optimization failed ({opt.error})"]

    alerts = []
    alloc = opt.allocation
    target = alloc.get("target_demand_mw", 0)
    mismatch = abs(alloc.get("mismatch_mw", 0))
    if target > 0 and (100 * mismatch / target) > 10:
        alerts.append(f"{city_name}: high supply-demand mismatch ({mismatch:.0f} MW unmet)")
    if alloc.get("battery_conflict"):
        alerts.append(f"{city_name}: battery charge/discharge conflict detected")
    if opt.grid_stability_score is not None and opt.grid_stability_score < 70:
        alerts.append(f"{city_name}: low grid stability score ({opt.grid_stability_score:.1f})")
    return alerts


@router.get("/overview", response_model=NationalOverview)
async def get_national_overview(
    session: AsyncSession = Depends(get_session),
    forecast_use_case: ForecastCityLoadUseCase = Depends(get_forecast_use_case),
    _user=Depends(require_any_authenticated_role),
) -> NationalOverview:
    city_repo = CityRepository(session)
    forecast_repo = ForecastRepository(session)
    forecaster = get_forecaster()
    live_optimizer = get_live_optimization_service()

    cities = await city_repo.list_all()
    city_overviews: list[CityOverview] = []
    all_alerts: list[str] = []

    current_demand_sum, forecast_sum, opt_score_sum, stability_sum = 0.0, 0.0, 0.0, 0.0
    demand_dates: list[str] = []
    cost_sum, loss_sum, co2_sum, renewable_sum = 0.0, 0.0, 0.0, 0.0
    cities_with_opt, pending = 0, 0
    stability_count, cost_count, loss_count = 0, 0, 0

    for city in cities:
        live_result = None
        current_demand_mw = demand_date = None
        try:
            # Newest day with a full 14-day window, asked of the forecaster itself so the date can never
            # disagree with what the models can actually use.
            latest_data_date = forecaster.latest_available_date(city.name)
            observed_date, observed_demand = forecaster.latest_observation(city.name)
            current_demand_mw = observed_demand
            demand_date = observed_date.isoformat()
            current_demand_sum += observed_demand
            demand_dates.append(demand_date)
            live_result = forecast_use_case.execute(
                ForecastCityLoadInput(
                    city=city.name,
                    horizon=ForecastHorizon.NEXT_DAY,
                    as_of_date=latest_data_date,
                )
            )
            # Audit trail WITHOUT duplicates: only write a row when this exact forecast isn't stored yet.
            stored = await forecast_repo.get_for_key(
                city.id, live_result.horizon.value, live_result.as_of_date, live_result.model_version
            )
            if stored is None:
                await forecast_repo.create(
                    city_id=city.id,
                    horizon=live_result.horizon.value,
                    as_of_date=live_result.as_of_date,
                    target_date=live_result.target_date,
                    predicted_mw=live_result.predicted_mw,
                    model_version=live_result.model_version,
                )
        except (
            ForecastUnavailableError,
            InsufficientForecastHistoryError,
            InsufficientHistoryError,
            UnknownCityError,
            FileNotFoundError,
            ValueError,
        ):
            # Missing daily data/model is unavailable telemetry, not zero or a fallback to an old forecast.
            live_result = None

        latest_forecast_mw = forecast_as_of_date = forecast_target_date = None
        live_opt = None
        if live_result is not None:
            latest_forecast_mw = live_result.predicted_mw
            forecast_as_of_date = live_result.as_of_date.isoformat()
            forecast_target_date = live_result.target_date.isoformat()
            forecast_sum += latest_forecast_mw
            # Non-blocking: cached result for this exact forecast, or queue it and report "running".
            live_opt = live_optimizer.request(
                city.name, live_result.predicted_mw, forecast_as_of_date, live_result.model_version
            )

        optimization_score = stability = cost_pct = loss_pct = co2_pct = renewable_pct = None
        if live_opt is not None and live_opt.status == "ready":
            optimization_score = live_opt.optimization_score
            stability = live_opt.grid_stability_score
            cost_pct = live_opt.cost_reduction_pct
            loss_pct = live_opt.power_loss_reduction_pct
            co2_pct = live_opt.co2_reduction_pct
            renewable_pct = _renewable_pct(live_opt.allocation)

            opt_score_sum += optimization_score
            if stability is not None:
                stability_sum += stability
                stability_count += 1
            if cost_pct is not None:
                cost_sum += cost_pct
                cost_count += 1
            if loss_pct is not None:
                loss_sum += loss_pct
                loss_count += 1
            co2_sum += co2_pct
            renewable_sum += renewable_pct
            cities_with_opt += 1
        elif live_opt is not None and live_opt.status == "running":
            pending += 1

        city_overviews.append(CityOverview(
            city_id=city.id,
            city_name=city.name,
            current_demand_mw=current_demand_mw,
            demand_date=demand_date,
            latest_forecast_mw=latest_forecast_mw,
            forecast_as_of_date=forecast_as_of_date,
            forecast_target_date=forecast_target_date,
            optimization_status=live_opt.status if live_opt else None,
            optimization_demand_mw=live_opt.demand_mw if live_opt else None,
            latest_optimization_score=optimization_score,
            grid_stability_score=stability,
            cost_reduction_pct=cost_pct,
            power_loss_reduction_pct=loss_pct,
            co2_reduction_pct=co2_pct,
            renewable_pct=renewable_pct,
            has_optimization_data=optimization_score is not None,
            has_forecast_data=live_result is not None,
        ))
        all_alerts.extend(_build_alerts(city.name, live_result is not None, live_opt))

    await session.commit()

    def _avg(total: float, count: int) -> float | None:
        return round(total / count, 2) if count > 0 else None

    return NationalOverview(
        total_cities=len(cities),
        cities_with_data=cities_with_opt,
        optimizations_pending=pending,
        current_demand_mw=round(current_demand_sum, 2) if demand_dates else None,
        demand_date=min(demand_dates) if demand_dates and len(set(demand_dates)) == 1 else None,
        national_forecast_demand_mw=round(forecast_sum, 2) if forecast_sum > 0 else None,
        avg_optimization_score=_avg(opt_score_sum, cities_with_opt),
        avg_grid_stability_score=_avg(stability_sum, stability_count),
        avg_cost_reduction_pct=_avg(cost_sum, cost_count),
        avg_power_loss_reduction_pct=_avg(loss_sum, loss_count),
        avg_co2_reduction_pct=_avg(co2_sum, cities_with_opt),
        avg_renewable_pct=_avg(renewable_sum, cities_with_opt),
        system_alerts=all_alerts,
        cities=city_overviews,
    )