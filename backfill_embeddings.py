"""Index existing POs. Restartable; unchanged content/model pairs are skipped."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.database import Database
from app.po.models import PurchaseOrder
from app.rag.service import index_orders


async def backfill():
    load_dotenv(Path(__file__).with_name(".env"))
    settings = Settings()
    database = Database(settings.database_url)
    last_id = None
    total = 0
    try:
        while True:
            async with database.sessions() as session, session.begin():
                statement = (
                    select(PurchaseOrder)
                    .options(selectinload(PurchaseOrder.items))
                    .order_by(PurchaseOrder.id)
                    .limit(10)
                )
                if last_id is not None:
                    statement = statement.where(PurchaseOrder.id > last_id)
                orders = list((await session.scalars(statement)).all())
                if not orders:
                    break
                total += await index_orders(session, settings, orders)
                last_id = orders[-1].id
            print(f"Indexed {total} new/changed records", flush=True)
    finally:
        await database.close()
    print(f"Backfill complete: {total} records updated")


if __name__ == "__main__":
    asyncio.run(backfill())
