import sys
from pathlib import Path

# Add project root and src to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import asyncio
import logging
from datetime import datetime, timezone
import pymongo
from boardmeet_stt.core.config import settings
from boardmeet_stt.core.db import MongoDBManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("init_db")

SAMPLE_DIRECTORS = [
    {
        "name": "Mr. Rajesh Deshmukh",
        "designation": "Managing Director & CEO",
        "voice_embedding": None,
        "is_active": True,
        "created_at": datetime.now(timezone.utc)
    },
    {
        "name": "Mrs. Priya Sharma",
        "designation": "Chief Financial Officer (CFO)",
        "voice_embedding": None,
        "is_active": True,
        "created_at": datetime.now(timezone.utc)
    },
    {
        "name": "Mr. Vikram Joshi",
        "designation": "Independent Director",
        "voice_embedding": None,
        "is_active": True,
        "created_at": datetime.now(timezone.utc)
    },
    {
        "name": "Dr. Amit Patil",
        "designation": "Executive Director",
        "voice_embedding": None,
        "is_active": True,
        "created_at": datetime.now(timezone.utc)
    }
]

SAMPLE_GLOSSARY = [
    { "wrong_phrase": "ebita", "correct_term": "EBITDA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "e bit da", "correct_term": "EBITDA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "ebitda", "correct_term": "EBITDA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "kasa", "correct_term": "CASA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "casa", "correct_term": "CASA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "kaasa", "correct_term": "CASA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "capex", "correct_term": "CAPEX", "category": "corporate", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "cap ex", "correct_term": "CAPEX", "category": "corporate", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "npa", "correct_term": "NPA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "non performing asset", "correct_term": "NPA", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "crar", "correct_term": "CRAR", "category": "banking", "created_at": datetime.now(timezone.utc) },
    { "wrong_phrase": "c rar", "correct_term": "CRAR", "category": "banking", "created_at": datetime.now(timezone.utc) }
]


async def main():
    logger.info(f"Connecting to MongoDB at {settings.MONGO_URI}...")
    mgr = MongoDBManager()
    connected = await mgr.connect()

    if not connected:
        logger.error(f"Cannot connect to MongoDB at {settings.MONGO_URI}. Ensure MongoDB is running.")
        return

    db = mgr.get_async_db()

    # 1. Seed Directors
    directors_count = await db["directors"].count_documents({})
    if directors_count == 0:
        await db["directors"].insert_many(SAMPLE_DIRECTORS)
        logger.info(f"Seeded {len(SAMPLE_DIRECTORS)} sample directors into 'directors' collection.")
    else:
        logger.info(f"'directors' collection already has {directors_count} documents. Skipping seed.")

    # 2. Seed Glossary
    glossary_count = await db["glossary"].count_documents({})
    if glossary_count == 0:
        await db["glossary"].insert_many(SAMPLE_GLOSSARY)
        logger.info(f"Seeded {len(SAMPLE_GLOSSARY)} terms into 'glossary' collection.")
    else:
        logger.info(f"'glossary' collection already has {glossary_count} documents. Skipping seed.")

    # 3. Check meetings collection
    meetings_count = await db["meetings"].count_documents({})
    logger.info(f"'meetings' collection initialized. Current meetings count: {meetings_count}")

    logger.info("MongoDB initialization completed successfully!")
    await mgr.close()


if __name__ == "__main__":
    asyncio.run(main())
