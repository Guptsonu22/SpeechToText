from copy import deepcopy
import os
from unittest.mock import patch

os.environ["TESTING"] = "1"

from bson import ObjectId
from fastapi.testclient import TestClient
import pytest

from boardmeet_stt.api.main import app
from boardmeet_stt.mom import (
    DEFAULT_BANKING_GLOSSARY,
    GlossaryCorrector,
    compute_speaker_summary,
    load_glossary_corrector,
    merge_words_and_speakers,
)
from boardmeet_stt.schemas.schemas import MoMBlock, SpeakerSegment, WordTimestamp

client = TestClient(app)


class _AsyncCursor:
    def __init__(self, docs):
        self._docs = docs
        self._idx = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx >= len(self._docs):
            raise StopAsyncIteration
        item = deepcopy(self._docs[self._idx])
        self._idx += 1
        return item


class _InsertOneResult:
    def __init__(self, inserted_id):
        self.inserted_id = inserted_id


class _InMemoryCollection:
    def __init__(self):
        self.docs = []

    def find(self, query=None):
        query = query or {}
        matched = [
            d for d in self.docs if all(d.get(k) == v for k, v in query.items())
        ]
        return _AsyncCursor(matched)

    async def find_one(self, query):
        for d in self.docs:
            if all(d.get(k) == v for k, v in query.items()):
                return deepcopy(d)
        return None

    async def insert_one(self, doc):
        stored = deepcopy(doc)
        if "_id" not in stored:
            stored["_id"] = ObjectId()
        self.docs.append(stored)
        return _InsertOneResult(stored["_id"])

    async def update_one(self, query, update):
        for d in self.docs:
            if all(d.get(k) == v for k, v in query.items()):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        d[k] = deepcopy(v)
                return

    async def delete_one(self, query):
        for idx, d in enumerate(self.docs):
            if all(d.get(k) == v for k, v in query.items()):
                self.docs.pop(idx)
                return


class _FakeAsyncDB:
    def __init__(self):
        self.collections = {"glossary": _InMemoryCollection()}

    def __getitem__(self, name):
        return self.collections[name]


def test_merger_zero_overlap_boundary_fallback_and_far_gap():
    """Words in tiny gaps or point timestamps match nearest segment within max_gap_sec; distant words remain unidentified."""
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=1.0, confidence=0.92),
        SpeakerSegment(speaker_id="Mrs. Priya Sharma (CFO)", start=2.0, end=4.0, confidence=0.88),
    ]
    words = [
        WordTimestamp(word="Q3", start=0.2, end=0.5),
        # Point timestamp inside segment 0 (overlap == 0.0 numerically, gap == 0.0)
        WordTimestamp(word="results", start=0.8, end=0.8),
        # Tiny 0.2s gap after segment 0 (closer to segment 0 [0.2s] than segment 1 [0.65s])
        WordTimestamp(word="approved", start=1.2, end=1.35),
        # Tiny 0.1s gap before segment 1
        WordTimestamp(word="CASA", start=1.8, end=1.9),
        # Far outside max_gap_sec=1.5 -> stays Unidentified Speaker
        WordTimestamp(word="outlier", start=10.0, end=10.4),
    ]

    blocks = merge_words_and_speakers(words, segments, max_gap_sec=1.5)
    assert len(blocks) == 3
    assert blocks[0].speaker_name == "Mr. Rajesh Deshmukh (MD)"
    assert blocks[0].text == "Q3 results approved"
    assert blocks[1].speaker_name == "Mrs. Priya Sharma (CFO)"
    assert blocks[1].text == "CASA"
    assert blocks[2].speaker_name == "Unidentified Speaker"
    assert blocks[2].text == "outlier"


def test_merger_punctuation_smoothing_and_clean_joining():
    """Loose punctuation tokens stay attached to preceding speaker and join cleanly without stray spaces."""
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=2.0),
        SpeakerSegment(speaker_id="Dr. Amit Patil (ED)", start=2.5, end=5.0),
    ]
    words = [
        WordTimestamp(word="Namaskar", start=0.3, end=0.8),
        # Boundary punctuation falls in silence gap -> must stick to Mr. Deshmukh cleanly
        WordTimestamp(word=",", start=2.1, end=2.15),
        WordTimestamp(word="directors", start=1.0, end=1.6),
        WordTimestamp(word=".", start=2.2, end=2.25),
        WordTimestamp(word="धन्यवाद", start=2.6, end=3.2),
        WordTimestamp(word="।", start=5.1, end=5.15),
    ]

    blocks = merge_words_and_speakers(words, segments)
    # Word index 0..3 belong to Deshmukh (1 block), index 4..5 to Patil (1 block)
    assert len(blocks) == 2
    assert blocks[0].speaker_name == "Mr. Rajesh Deshmukh (MD)"
    assert blocks[0].text == "Namaskar, directors."
    assert blocks[1].speaker_name == "Dr. Amit Patil (ED)"
    assert blocks[1].text == "धन्यवाद।"


def test_merger_designation_lookup_and_unidentified_safety():
    """Director designations enrich clean speaker names while ignoring raw SPEAKER_XX labels."""
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=2.0),
        SpeakerSegment(speaker_id="Unidentified Speaker (SPEAKER_01)", start=2.5, end=4.5),
    ]
    words = [
        WordTimestamp(word="EBITDA", start=0.3, end=0.8),
        WordTimestamp(word="Noted", start=3.0, end=3.5),
    ]

    blocks = merge_words_and_speakers(
        words,
        segments,
        director_designations={"Mr. Rajesh Deshmukh (MD)": "Managing Director & CEO"},
    )
    assert len(blocks) == 2
    assert blocks[0].speaker_name == "Mr. Rajesh Deshmukh"
    assert blocks[0].designation == "Managing Director & CEO"
    assert blocks[1].speaker_name == "Unidentified Speaker (SPEAKER_01)"
    assert blocks[1].designation is None


def test_compute_speaker_summary_aggregation():
    """Speaker summary aggregates talk-time, turns, words, and average confidence sorted descending."""
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=3.5, confidence=0.90),
        SpeakerSegment(speaker_id="Mrs. Priya Sharma (CFO)", start=4.0, end=9.0, confidence=0.80),
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=10.0, end=11.0, confidence=0.94),
    ]
    words = [
        WordTimestamp(word="Welcome", start=0.2, end=0.6),
        WordTimestamp(word="board", start=0.7, end=1.1),
        WordTimestamp(word="CASA", start=4.5, end=5.0),
        WordTimestamp(word="improved", start=5.1, end=5.8),
        WordTimestamp(word="greatly", start=6.0, end=6.5),
        WordTimestamp(word="Thanks", start=10.1, end=10.6),
    ]
    blocks = merge_words_and_speakers(words, segments, extract_designation=True)
    summary = compute_speaker_summary(blocks, segments=segments)

    assert len(summary) == 2
    assert summary[0]["speaker_name"] == "Mrs. Priya Sharma"
    assert summary[0]["designation"] == "CFO"
    assert summary[0]["talk_time_sec"] == 5.0
    assert summary[0]["turns_count"] == 1
    assert summary[0]["words_count"] == 3
    assert summary[0]["avg_confidence"] == 0.8

    assert summary[1]["speaker_name"] == "Mr. Rajesh Deshmukh"
    assert summary[1]["talk_time_sec"] == 4.5
    assert summary[1]["turns_count"] == 2
    assert summary[1]["words_count"] == 3
    assert summary[1]["avg_confidence"] == 0.92


def test_glossary_longest_phrase_first_and_unicode_boundaries():
    """Longest-phrase-first single pass handles multi-word terms, avoids partial sub-words, and supports Devanagari context."""
    corrector = GlossaryCorrector(
        [
            {"wrong_phrase": "asset", "correct_term": "ASSET_RAW"},
            {"wrong_phrase": "non performing asset", "correct_term": "NPA"},
            {"wrong_phrase": "e bit da", "correct_term": "EBITDA"},
            {"wrong_phrase": "ebita", "correct_term": "EBITDA"},
            {"wrong_phrase": "casa", "correct_term": "CASA"},
            {"wrong_phrase": "kasa", "correct_term": "CASA"},
            {"wrong_phrase": "कासा", "correct_term": "CASA"},
        ]
    )

    sample = "कंपनीचा ebita आणि non   performing asset (kasa) सुधारला आहे; कासा ratio वर e bit da वाढला, casanova asset_test untouched."
    fixed, count, term_counts = corrector.correct_text_with_stats(sample)

    assert "EBITDA" in fixed
    assert "NPA" in fixed
    assert "(CASA)" in fixed
    assert "CASA ratio" in fixed
    assert "casanova" in fixed  # kasa must NOT trigger inside another word? Note 'casa' wasn't in custom rules, verify 'casanova' intact
    assert "asset_test" in fixed  # '_' counts as \w so partial match rejected
    assert "ASSET_RAW" not in fixed  # longest match 'non performing asset' took precedence over 'asset'
    assert count == 5
    assert term_counts == {"EBITDA": 2, "NPA": 1, "CASA": 2}


@pytest.mark.asyncio
async def test_glossary_correct_blocks_non_mutating_and_db_loader():
    """correct_blocks creates deep-copied standardized blocks and load_glossary_corrector overlays DB rules."""
    fake_db = _FakeAsyncDB()
    await fake_db["glossary"].insert_one(
        {"wrong_phrase": "net interest", "correct_term": "NIM", "category": "banking"}
    )
    await fake_db["glossary"].insert_one(
        {"wrong_phrase": "ebita", "correct_term": "Adjusted EBITDA", "category": "corporate"}
    )

    corrector = await load_glossary_corrector(fake_db, include_defaults=True)
    original_blocks = [
        MoMBlock(
            speaker_name="Mrs. Priya Sharma",
            designation="CFO",
            start_time="00:05",
            end_time="00:12",
            text="Our ebita and net interest grew along with kasa ratio.",
            words=[
                WordTimestamp(word="Our", start=5.0, end=5.2),
                WordTimestamp(word="ebita", start=5.3, end=5.8),
                WordTimestamp(word="kasa", start=8.0, end=8.5),
            ],
        )
    ]

    updated_blocks, stats = corrector.correct_blocks(original_blocks)

    # Original objects remain untouched
    assert original_blocks[0].text == "Our ebita and net interest grew along with kasa ratio."
    assert original_blocks[0].words[1].word == "ebita"

    # Updated blocks apply DB overrides + default banking terms
    assert updated_blocks[0].text == "Our Adjusted EBITDA and NIM grew along with CASA ratio."
    assert updated_blocks[0].words[1].word == "Adjusted EBITDA"
    assert updated_blocks[0].words[2].word == "CASA"
    assert stats["total_replacements"] == 3
    assert stats["blocks_modified"] == 1
    assert stats["matched_terms"] == {"Adjusted EBITDA": 1, "NIM": 1, "CASA": 1}


def test_glossary_api_crud_seed_and_error_guards():
    """Verify full Glossary CRUD API: POST duplicate 409, blank 400, idempotent seed, PATCH, DELETE, and 503."""
    with patch("boardmeet_stt.api.routers.glossary.db_manager.get_async_db", return_value=None):
        r_503 = client.get("/api/glossary")
        assert r_503.status_code == 503

    fake_db = _FakeAsyncDB()
    with patch("boardmeet_stt.api.routers.glossary.db_manager.get_async_db", return_value=fake_db):
        # Blank phrase rejected (400)
        r_blank = client.post(
            "/api/glossary",
            json={"wrong_phrase": "   ", "correct_term": "EBITDA", "category": "banking"},
        )
        assert r_blank.status_code == 400

        # Valid create with extra spaces -> normalized lowercase
        r_create = client.post(
            "/api/glossary",
            json={"wrong_phrase": "  E  Bit  Da ", "correct_term": "EBITDA", "category": "banking"},
        )
        assert r_create.status_code == 201
        created = r_create.json()
        assert created["wrong_phrase"] == "e bit da"
        item_id = created["_id"]

        # Duplicate conflict (409)
        r_dup = client.post(
            "/api/glossary",
            json={"wrong_phrase": "e bit da", "correct_term": "EBITDA", "category": "banking"},
        )
        assert r_dup.status_code == 409

        # Seed defaults skips existing 'e bit da' cleanly and is idempotent on repeat
        r_seed1 = client.post("/api/glossary/seed")
        assert r_seed1.status_code == 200
        seed1 = r_seed1.json()
        assert seed1["inserted_count"] == len(DEFAULT_BANKING_GLOSSARY) - 1
        assert seed1["skipped_count"] == 1
        assert seed1["total_rules"] == len(DEFAULT_BANKING_GLOSSARY)

        r_seed2 = client.post("/api/glossary/seed")
        assert r_seed2.status_code == 200
        assert r_seed2.json()["inserted_count"] == 0

        # List with category filter
        r_list = client.get("/api/glossary?category=corporate")
        assert r_list.status_code == 200
        assert all(item["category"] == "corporate" for item in r_list.json())

        # PATCH validation & success
        assert client.patch("/api/glossary/bad_id", json={"correct_term": "X"}).status_code == 400
        assert client.patch(f"/api/glossary/{ObjectId()}", json={"correct_term": "X"}).status_code == 404
        assert client.patch(f"/api/glossary/{item_id}", json={"correct_term": "   "}).status_code == 400
        assert client.patch(f"/api/glossary/{item_id}", json={"wrong_phrase": "ebita"}).status_code == 409

        r_patch = client.patch(
            f"/api/glossary/{item_id}",
            json={"correct_term": "EBITDA (Adjusted)", "category": "corporate"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["correct_term"] == "EBITDA (Adjusted)"
        assert r_patch.json()["category"] == "corporate"

        # DELETE validation & success
        assert client.delete("/api/glossary/bad_id").status_code == 400
        assert client.delete(f"/api/glossary/{item_id}").status_code == 200
        assert client.delete(f"/api/glossary/{item_id}").status_code == 404


def test_glossary_devanagari_danda_boundary_and_noop_stats():
    """Devanagari danda/punctuation acts as valid word boundary and already-correct terms do not inflate counts."""
    corrector = GlossaryCorrector(DEFAULT_BANKING_GLOSSARY)

    fixed_danda, count_danda, terms_danda = corrector.correct_text_with_stats("कंपनीचा ebita। आणि npa॥")
    assert fixed_danda == "कंपनीचा EBITDA। आणि NPA॥"
    assert count_danda == 2
    assert terms_danda == {"EBITDA": 1, "NPA": 1}

    # Exact-case already standardized input must yield 0 replacements
    unchanged, count_noop, terms_noop = corrector.correct_text_with_stats("EBITDA, CASA, and CRAR remain strong.")
    assert unchanged == "EBITDA, CASA, and CRAR remain strong."
    assert count_noop == 0
    assert terms_noop == {}


def test_merger_dedups_summary_with_default_blocks_and_skips_blank_words():
    """Whitespace-only words produce no blank blocks and summary merges speaker keys across blocks+segments."""
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=4.0, confidence=0.95),
    ]
    words = [
        WordTimestamp(word="   ", start=0.1, end=0.2),
        WordTimestamp(word="Agreed", start=0.5, end=1.0),
        WordTimestamp(word="sir", start=1.1, end=1.5),
    ]
    default_blocks = merge_words_and_speakers(words, segments)
    assert len(default_blocks) == 1
    assert default_blocks[0].text == "Agreed sir"

    summary = compute_speaker_summary(default_blocks, segments=segments)
    assert len(summary) == 1
    assert summary[0]["speaker_name"] == "Mr. Rajesh Deshmukh"
    assert summary[0]["designation"] == "MD"
    assert summary[0]["turns_count"] == 1
    assert summary[0]["talk_time_sec"] == 4.0


def test_glossary_redos_phrase_length_and_rule_count_caps():
    """Verify oversized phrases (>120 chars) and excess rules (>500) are capped safely."""
    from pydantic import ValidationError
    from boardmeet_stt.mom.glossary import MAX_GLOSSARY_RULES, MAX_PHRASE_LENGTH
    from boardmeet_stt.schemas.schemas import GlossaryItem

    with pytest.raises(ValidationError):
        GlossaryItem(wrong_phrase="a" * (MAX_PHRASE_LENGTH + 1), correct_term="OK")

    many_rules = [
        {"wrong_phrase": f"term{i}", "correct_term": f"TERM{i}"}
        for i in range(MAX_GLOSSARY_RULES + 25)
    ]
    many_rules.append({"wrong_phrase": "x" * (MAX_PHRASE_LENGTH + 5), "correct_term": "SKIP"})
    corrector = GlossaryCorrector(many_rules)
    assert len(corrector.rules) == MAX_GLOSSARY_RULES


def test_merger_preserves_single_word_interjections_and_bridges_same_speaker_gaps():
    """
    Verify genuine 1-word speaker transitions are preserved cleanly as their own MoMBlock,
    and words in short intra-turn pauses between two segments of the same speaker are bridged.
    """
    segments = [
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=0.0, end=2.0),
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=3.2, end=5.5),
        SpeakerSegment(speaker_id="Mrs. Priya Sharma (CFO)", start=5.6, end=6.25),
        SpeakerSegment(speaker_id="Mr. Rajesh Deshmukh (MD)", start=6.3, end=9.0),
    ]
    words = [
        WordTimestamp(word="Revenue", start=0.3, end=0.9),
        # Word falls in 1.2s pause between two MD segments; even with tight max_gap_sec=0.4 must stay MD (not Unidentified)
        WordTimestamp(word="grew", start=2.55, end=2.70),
        WordTimestamp(word="strongly", start=3.4, end=4.1),
        # Single-word 0.65s interjection by CFO must NOT be swallowed
        WordTimestamp(word="Agreed", start=5.7, end=6.15),
        WordTimestamp(word=".", start=6.16, end=6.18),
        WordTimestamp(word="Continuing", start=6.5, end=7.2),
    ]

    blocks = merge_words_and_speakers(words, segments, max_gap_sec=0.4)
    assert len(blocks) == 3
    assert blocks[0].speaker_name == "Mr. Rajesh Deshmukh (MD)"
    assert blocks[0].text == "Revenue grew strongly"
    assert blocks[1].speaker_name == "Mrs. Priya Sharma (CFO)"
    assert blocks[1].text == "Agreed."
    assert blocks[2].speaker_name == "Mr. Rajesh Deshmukh (MD)"
    assert blocks[2].text == "Continuing"
