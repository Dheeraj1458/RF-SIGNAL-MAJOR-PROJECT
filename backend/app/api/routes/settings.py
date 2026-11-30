import json

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import WRITE
from app.db.init_db import CORE_SETTINGS, DEFAULT_SETTINGS
from app.db.session import get_db
from app.models import AppSetting
from app.schemas.settings import AppSettings, AppSettingsUpdate

router = APIRouter()


def load_settings(db: Session) -> AppSettings:
    """Stored values over defaults; core dataset requirements always come from the code."""
    stored = {row.key: json.loads(row.value) for row in db.scalars(select(AppSetting))}
    merged = {**DEFAULT_SETTINGS, **{k: v for k, v in stored.items() if k in AppSettings.model_fields}}
    merged.update(CORE_SETTINGS)
    try:
        return AppSettings(**merged)
    except ValidationError:
        # A stored value became invalid (e.g. older schema): fall back to defaults for safety.
        return AppSettings(**{**DEFAULT_SETTINGS, **CORE_SETTINGS})


def _save(db: Session, values: dict) -> None:
    for key, value in values.items():
        row = db.get(AppSetting, key)
        if row is None:
            db.add(AppSetting(key=key, value=json.dumps(value)))
        else:
            row.value = json.dumps(value)
    db.commit()


@router.get("", response_model=AppSettings)
def read_settings(db: Session = Depends(get_db)) -> AppSettings:
    return load_settings(db)


@router.get("/defaults", response_model=AppSettings)
def default_settings() -> AppSettings:
    return AppSettings(**{**DEFAULT_SETTINGS, **CORE_SETTINGS})


@router.put("", response_model=AppSettings, dependencies=WRITE)
def update_settings(payload: AppSettingsUpdate, db: Session = Depends(get_db)) -> AppSettings:
    changes = payload.model_dump(exclude_none=True)
    current = load_settings(db).model_dump()
    try:  # validate the combined result (e.g. ratios summing to 1) before saving anything
        AppSettings(**{**current, **changes})
    except ValidationError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, exc.errors(include_url=False, include_input=False, include_context=False)
        ) from None
    _save(db, changes)
    return load_settings(db)


@router.post("/reset", response_model=AppSettings, dependencies=WRITE)
def reset_settings(db: Session = Depends(get_db)) -> AppSettings:
    _save(db, DEFAULT_SETTINGS)
    return load_settings(db)
