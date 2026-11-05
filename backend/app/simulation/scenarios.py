"""Weather scenario definitions shared by every supported city."""
from dataclasses import dataclass

from app.application.forecasting.forecast_city_load_use_case import SUPPORTED_CITIES


@dataclass(frozen=True)
class WeatherPerturbation:
    """Deltas applied to real weather feature columns across the LSTM's
    lookback window. Additive where a shift makes physical sense
    (temperature, wind, precipitation); multiplicative for solar
    irradiance (cloud cover scales it, doesn't just shift it)."""
    temperature_c_delta: float = 0.0
    humidity_pct_delta: float = 0.0
    wind_speed_kmph_delta: float = 0.0
    solar_irradiance_multiplier: float = 1.0
    precipitation_mm_delta: float = 0.0


@dataclass(frozen=True)
class WeatherScenario:
    key: str
    name: str
    city: str
    description: str
    perturbation: WeatherPerturbation


def _build_weather_scenarios() -> dict[str, WeatherScenario]:
    scenarios: dict[str, WeatherScenario] = {}
    for city in sorted(SUPPORTED_CITIES):
        slug = city.lower()
        scenarios[f"heatwave_{slug}"] = WeatherScenario(
            key=f"heatwave_{slug}",
            name=f"Heatwave in {city}",
            city=city,
            description="+8°C and -10% humidity across the 14-day lookback window.",
            perturbation=WeatherPerturbation(
                temperature_c_delta=8.0, humidity_pct_delta=-10.0
            ),
        )
        scenarios[f"cloud_cover_{slug}"] = WeatherScenario(
            key=f"cloud_cover_{slug}",
            name=f"Heavy Cloud Cover in {city}",
            city=city,
            description="60% lower solar irradiance across the 14-day lookback window.",
            perturbation=WeatherPerturbation(solar_irradiance_multiplier=0.4),
        )
    return scenarios


WEATHER_SCENARIOS = _build_weather_scenarios()