"""平台访问统计上报接口。"""

from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import get_db
from app.models.user import PlatformMetricEvent
from app.repositories.metrics import MetricEventRepository

router = APIRouter(prefix="/metrics", tags=["平台统计"])
LOCAL_TIMEZONE = ZoneInfo("Asia/Shanghai")


class VisitEventRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    visitor_id: str = Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    path: str = Field(default="/", min_length=1, max_length=500)


@router.post("/visits", status_code=status.HTTP_204_NO_CONTENT, summary="上报一次访问")
async def record_visit(payload: VisitEventRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    now = datetime.now(LOCAL_TIMEZONE)
    await MetricEventRepository(db).add(
        PlatformMetricEvent(
            event_type="visit",
            visitor_id=payload.visitor_id,
            event_date=now.date(),
            path=payload.path,
            event_metadata={"timezone": "Asia/Shanghai"},
        )
    )
    await db.commit()
