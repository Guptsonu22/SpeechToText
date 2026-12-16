import os
os.environ["TESTING"] = "1"

import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from boardmeet_stt.core.config import settings
from boardmeet_stt.schemas.schemas import (
    WordTimestamp,
    SpeakerSegment,
    MoMBlock,
    DirectorCreate,
    DirectorInDB,
    MeetingCreate,
    MeetingInDB,
    MeetingStatus,
    GlossaryItem,
    GlossaryCategory,
    HealthResponse
)
from boardmeet_stt.api.main import app
from boardmeet_stt.stt.factory import get_stt_provider
from boardmeet_stt.diarization.enrollment import compute_cosine_similarity, match_speaker_to_directors
from boardmeet_stt.mom.merger import merge_words_and_speakers
from boardmeet_stt.mom.glossary import GlossaryCorrector


client = TestClient(app)


def test_gate0_health_endpoint_contract():
    """Verify FastAPI /health endpoint schema contract."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "db" in data
    assert data["status"] == "ok"
    assert data["db"] in ("connected", "disconnected")


def test_gate0_health_connected_mock():
    """Verify that when db_manager reports connected, /health returns exact Gate 0 expected payload."""
    with patch("boardmeet_stt.core.db.db_manager.is_connected", new=AsyncMock(return_value=True)):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "db": "connected"
        }


def test_gate0_schemas_validation():
    """Test all core Pydantic schemas required in Phase 0."""
    # 1. WordTimestamp
    wt = WordTimestamp(word="Namaskar", start=0.6, end=1.1, confidence=0.98)
    assert wt.word == "Namaskar"
    assert wt.start == 0.6
    assert wt.end == 1.1

    # 2. SpeakerSegment
    seg = SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=5.2)
    assert seg.speaker_id == "SPEAKER_00"

    # 3. Director schemas
    dummy_vec = [0.1] * 512
    director = DirectorCreate(
        name="Mr. Rajesh Deshmukh",
        designation="Managing Director & CEO",
        voice_embedding=dummy_vec
    )
    assert len(director.voice_embedding) == 512
    assert director.is_active is True

    # 4. Glossary schemas
    g_item = GlossaryItem(
        wrong_phrase="ebita",
        correct_term="EBITDA",
        category=GlossaryCategory.BANKING
    )
    assert g_item.correct_term == "EBITDA"

    # 5. Meeting schemas
    mtg = MeetingCreate(title="Q3 FY26 Board of Directors Meeting")
    assert mtg.title == "Q3 FY26 Board of Directors Meeting"


def test_stt_gateway_factory():
    """Verify modular connector architecture for STT gateway."""
    mock_prov = get_stt_provider("mtg_01", "mock")
    assert mock_prov.__class__.__name__ == "MockSarvamProvider"

    aws_prov = get_stt_provider("mtg_01", "sarvam_aws")
    assert aws_prov.__class__.__name__ == "SarvamAWSProvider"

    ws_prov = get_stt_provider("mtg_01", "sarvam_ws")
    assert ws_prov.__class__.__name__ == "SarvamGenericWSProvider"


def test_cosine_similarity_calculation():
    """Verify Pyannote voice embedding matching logic."""
    vec1 = [1.0] * 512
    vec2 = [1.0] * 512
    score = compute_cosine_similarity(vec1, vec2)
    assert pytest.approx(score, 0.001) == 1.0

    directors = [{
        "name": "Mr. Rajesh Deshmukh",
        "designation": "MD",
        "voice_embedding": vec1
    }]
    matched_name, sim = match_speaker_to_directors(vec2, directors, threshold=0.75)
    assert matched_name == "Mr. Rajesh Deshmukh (MD)"
    assert sim >= 0.75


def test_mom_merger_and_glossary():
    """Verify timestamp overlap merging and corporate glossary correction."""
    words = [
        WordTimestamp(word="ebita", start=0.5, end=1.0),
        WordTimestamp(word="growth", start=1.1, end=1.5),
        WordTimestamp(word="achieved", start=1.6, end=2.0)
    ]
    segments = [
        SpeakerSegment(speaker_id="Mr. Deshmukh (MD)", start=0.0, end=3.0)
    ]

    blocks = merge_words_and_speakers(words, segments)
    assert len(blocks) == 1
    assert blocks[0].speaker_name == "Mr. Deshmukh (MD)"

    corrector = GlossaryCorrector([{"wrong_phrase": "ebita", "correct_term": "EBITDA"}])
    corrected_text = corrector.correct_text(blocks[0].text)
    assert corrected_text == "EBITDA growth achieved"
