import os

import pandas as pd
import sqlalchemy as sa

# Connection string comes from the environment only (see .env.example).
DEFAULT_URL = os.environ.get("DATABASE_URL")


def get_engine(url: str | None = None) -> sa.Engine:
    url = url or DEFAULT_URL
    if not url:
        raise RuntimeError("Set DATABASE_URL (e.g. postgresql+psycopg2://user@host:5432/dbname)")
    return sa.create_engine(url, pool_pre_ping=True)


def read_sql(engine: sa.Engine, sql) -> pd.DataFrame:
    return pd.read_sql(sa.text(sql), engine)
