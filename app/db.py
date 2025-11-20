# app/db.py
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base

from .config import settings

DATABASE_URL = settings.database_url  # we'll add this in config.py

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set in environment")

engine: AsyncEngine = create_async_engine(
    DATABASE_URL,
    echo=False,  # set True if you want to see SQL logs
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)

Base = declarative_base()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
