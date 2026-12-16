// ==============================================================================
// MongoDB Initialization Script for Board Meeting Transcription System
// Automatically executed on first run of mongo docker container
// ==============================================================================

const targetDbName = process.env.MONGO_INITDB_DATABASE || "board_meeting_stt_db";
db = db.getSiblingDB(targetDbName);

print(`Creating collections and tenant-scoped indexes for ${targetDbName}...`);

// 1. Directors Collection
db.createCollection("directors");
db.directors.createIndex({ "org_id": 1, "is_active": 1 });
db.directors.createIndex({ "name": 1 });
db.directors.createIndex({ "is_active": 1 });

// Seed sample board directors (scoped to default org)
db.directors.insertMany([
  {
    "org_id": "default",
    "name": "Mr. Rajesh Deshmukh",
    "designation": "Managing Director & CEO",
    "voice_embedding": null,
    "is_active": true,
    "created_at": new Date()
  },
  {
    "org_id": "default",
    "name": "Mrs. Priya Sharma",
    "designation": "Chief Financial Officer (CFO)",
    "voice_embedding": null,
    "is_active": true,
    "created_at": new Date()
  },
  {
    "org_id": "default",
    "name": "Mr. Vikram Joshi",
    "designation": "Independent Director",
    "voice_embedding": null,
    "is_active": true,
    "created_at": new Date()
  },
  {
    "org_id": "default",
    "name": "Dr. Amit Patil",
    "designation": "Executive Director",
    "voice_embedding": null,
    "is_active": true,
    "created_at": new Date()
  }
]);

// 2. Meetings Collection
db.createCollection("meetings");
db.meetings.createIndex({ "org_id": 1, "status": 1, "created_at": -1 });
db.meetings.createIndex({ "status": 1 });
db.meetings.createIndex({ "created_at": -1 });

// 3. Corporate & Banking Glossary Collection
db.createCollection("glossary");
db.glossary.createIndex({ "org_id": 1, "wrong_phrase": 1 });
db.glossary.createIndex({ "wrong_phrase": 1 });
db.glossary.createIndex({ "category": 1 });

// Seed initial corporate & banking terms (scoped to default org)
db.glossary.insertMany([
  { "org_id": "default", "wrong_phrase": "ebita", "correct_term": "EBITDA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "e bit da", "correct_term": "EBITDA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "ebitda", "correct_term": "EBITDA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "kasa", "correct_term": "CASA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "casa", "correct_term": "CASA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "kaasa", "correct_term": "CASA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "capex", "correct_term": "CAPEX", "category": "corporate", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "cap ex", "correct_term": "CAPEX", "category": "corporate", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "npa", "correct_term": "NPA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "non performing asset", "correct_term": "NPA", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "crar", "correct_term": "CRAR", "category": "banking", "created_at": new Date() },
  { "org_id": "default", "wrong_phrase": "c rar", "correct_term": "CRAR", "category": "banking", "created_at": new Date() }
]);

print(`${targetDbName} collections and tenant-scoped indexes initialized successfully!`);
