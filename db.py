"""
Database layer.

Three tiers, chosen automatically:

1. MONGO_URL set  -> real MongoDB via Motor (async).  Production / Emergent / Atlas.
2. otherwise      -> montydb, a real on-disk MongoDB-compatible database
                     (data persists across restarts), wrapped to the same async
                     API so the application code is identical in every mode.

The app only ever uses the standard async Mongo calls:
    await db.<col>.insert_one(...) / find_one(...) / update_one(...)
    async for d in db.<col>.find(...)
"""
import os

MONGO_URL = os.getenv("MONGO_URL")
DB_NAME = os.getenv("DB_NAME", "eipi_trial_room")
DATA_DIR = os.getenv("DATA_DIR") or os.path.join(os.path.expanduser("~"), ".eipi-catalog", "data")

if MONGO_URL:
    from motor.motor_asyncio import AsyncIOMotorClient
    client = AsyncIOMotorClient(MONGO_URL)
    db = client[DB_NAME]
    BACKEND = "mongodb (motor)"
else:
    # Real on-disk database (montydb) exposed through a thin async adapter.
    from montydb import MontyClient

    class _AsyncCursor:
        def __init__(self, cursor):
            self._items = list(cursor)
            self._i = 0
        def __aiter__(self):
            return self
        async def __anext__(self):
            if self._i >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._i]
            self._i += 1
            return item

    class _AsyncCollection:
        def __init__(self, col):
            self._c = col
        async def insert_one(self, doc):
            return self._c.insert_one(doc)
        async def find_one(self, query):
            return self._c.find_one(query)
        async def update_one(self, query, update, upsert=False):
            return self._c.update_one(query, update, upsert=upsert)
        async def delete_one(self, query):
            return self._c.delete_one(query)
        async def delete_many(self, query):
            return self._c.delete_many(query)
        async def count_documents(self, query=None):
            return self._c.count_documents(query or {})
        def find(self, query=None):
            return _AsyncCursor(self._c.find(query or {}))

    class _AsyncDB:
        def __init__(self, mdb):
            self._db = mdb
        def __getattr__(self, name):
            return _AsyncCollection(self._db[name])

    os.makedirs(DATA_DIR, exist_ok=True)
    _client = MontyClient(DATA_DIR)
    db = _AsyncDB(_client[DB_NAME])
    BACKEND = f"montydb on-disk @ {DATA_DIR} (persists across restarts)"
