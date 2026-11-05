"""
Generation/infrastructure scenarios — mechanically distinct from weather
scenarios (see scenarios.py's module docstring): these override
DispatchProblem.capacity directly and re-run QAOA, rather than perturbing
LSTM input features. A city's generation capacity isn't a trained model
input, so there's no honest way to make the LSTM "know" about a plant
outage — this is squarely an optimization-layer concern, not a
forecasting one.
"""
from dataclasses import dataclass, replace

from app.quantum.generation_capacity import GenerationCapacity
from app.application.forecasting.forecast_city_load_use_case import SUPPORTED_CITIES


@dataclass(frozen=True)
class CapacityPerturbation:
    """Multipliers applied to each source's capacity. 0.0 = fully offline,
    1.0 = unaffected, >1.0 = increased capacity (e.g. a positive-case
    scenario like added wind generation)."""
    coal_multiplier: float = 1.0
    hydro_multiplier: float = 1.0
    wind_multiplier: float = 1.0
    solar_multiplier: float = 1.0

    def apply(self, capacity: GenerationCapacity) -> GenerationCapacity:
        return replace(
            capacity,
            coal_mw=capacity.coal_mw * self.coal_multiplier,
            hydro_mw=capacity.hydro_mw * self.hydro_multiplier,
            wind_mw=capacity.wind_mw * self.wind_multiplier,
            solar_mw=capacity.solar_mw * self.solar_multiplier,
        )


@dataclass(frozen=True)
class GenerationScenario:
    key: str
    name: str
    city: str
    description: str
    perturbation: CapacityPerturbation


def _build_generation_scenarios() -> dict[str, GenerationScenario]:
    scenarios: dict[str, GenerationScenario] = {}
    for city in sorted(SUPPORTED_CITIES):
        slug = city.lower()
        scenarios[f"solar_failure_{slug}"] = GenerationScenario(
            key=f"solar_failure_{slug}",
            name="Solar Generation Failure",
            city=city,
            description="All solar capacity is offline; dispatch compensates with other sources.",
            perturbation=CapacityPerturbation(solar_multiplier=0.0),
        )
        scenarios[f"coal_shutdown_{slug}"] = GenerationScenario(
            key=f"coal_shutdown_{slug}",
            name="Coal Plant Shutdown",
            city=city,
            description="All coal capacity is offline; dispatch relies on renewables and import.",
            perturbation=CapacityPerturbation(coal_multiplier=0.0),
        )
        scenarios[f"wind_increase_{slug}"] = GenerationScenario(
            key=f"wind_increase_{slug}",
            name="Wind Generation Increase",
            city=city,
            description="Wind capacity is increased by 50%.",
            perturbation=CapacityPerturbation(wind_multiplier=1.5),
        )
    return scenarios


GENERATION_SCENARIOS = _build_generation_scenarios()