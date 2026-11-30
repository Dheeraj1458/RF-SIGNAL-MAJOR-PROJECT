"""Minimal forward-only schema sync for SQLite.

`Base.metadata.create_all` creates missing tables but never adds columns to
existing ones. This adds any nullable column that a model defines but the
database lacks (e.g. Stage-1 databases gaining Stage-2 columns). It never
drops or alters columns.
"""

from __future__ import annotations

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.base import Base

log = logging.getLogger(__name__)


def add_missing_columns(engine: Engine) -> list[str]:
    added: list[str] = []
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            present = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in present:
                    continue
                if not col.nullable:
                    log.warning("Cannot auto-add NOT NULL column %s.%s", table.name, col.name)
                    continue
                col_type = col.type.compile(dialect=engine.dialect)
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col_type}'))
                added.append(f"{table.name}.{col.name}")
    if added:
        log.info("Added columns: %s", ", ".join(added))
    return added
