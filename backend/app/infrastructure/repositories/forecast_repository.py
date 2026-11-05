"""Repository for ForecastHistory persistence - same minimal pattern as
optimization_repository.py."""
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.db.models.forecast import ForecastHistory


class ForecastRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, **fields) -> ForecastHistory:
        record = ForecastHistory(**fields)
        self._session.add(record)
        await self._session.flush()
        return record

    async def get_for_key(
        self, city_id: int, horizon: str, as_of_date: date, model_version: str
    ) -> ForecastHistory | None:
        """The stored forecast for exactly this (city, horizon, as-of day, model version), if any.
        Used to keep repeated dashboard refreshes from inserting identical rows."""
        result = await self._session.execute(
            select(ForecastHistory)
            .where(
                ForecastHistory.city_id == city_id,
                ForecastHistory.horizon == horizon,
                ForecastHistory.as_of_date == as_of_date,
                ForecastHistory.model_version == model_version,
            )
            .order_by(ForecastHistory.id)
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_latest_for_city(self, city_id: int) -> ForecastHistory | None:
        result = await self._session.execute(
            select(ForecastHistory)
            .where(ForecastHistory.city_id == city_id)
            .order_by(ForecastHistory.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_history_for_city(self, city_id: int, limit: int = 200) -> list[ForecastHistory]:
        result = await self._session.execute(
            select(ForecastHistory)
            .where(ForecastHistory.city_id == city_id)
            .order_by(ForecastHistory.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())