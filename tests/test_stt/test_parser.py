import json

from boardmeet_stt.schemas.schemas import StreamParseResult
from boardmeet_stt.stt.parser import SarvamStreamParser


def test_parse_final_transcript_message():
    """Verify standard Sarvam Saaras v3 finalized transcript message parsing."""
    parser = SarvamStreamParser()
    raw_payload = json.dumps(
        {
            "type": "transcript",
            "is_final": True,
            "words": [
                {"word": "Namaskar", "start": 0.62, "end": 1.15, "confidence": 0.98},
                {"word": "directors", "start": 1.18, "end": 1.72, "confidence": 0.95},
            ],
        }
    )

    result = parser.parse_message(raw_payload)

    assert isinstance(result, StreamParseResult)
    assert result.is_final is True
    assert len(result.words) == 2
    assert result.words[0].word == "Namaskar"
    assert result.words[0].start == 0.62
    assert result.words[0].end == 1.15
    assert result.words[0].confidence == 0.98

    assert result.words[1].word == "directors"
    assert result.words[1].start == 1.18
    assert result.words[1].end == 1.72

    assert result.text_preview == "Namaskar directors"
    assert parser.finalized_words_count == 2
    assert parser.interim_words_count == 0


def test_parse_interim_transcript_message():
    """Verify interim (partial) hypotheses parsing for real-time live preview."""
    parser = SarvamStreamParser()
    raw_interim = json.dumps(
        {
            "type": "transcript",
            "is_final": False,
            "transcript": "Namaskar directors meeting",
            "words": [
                {"word": "Namaskar", "start": 0.62, "end": 1.15, "confidence": 0.85},
                {"word": "directors", "start": 1.18, "end": 1.72, "confidence": 0.80},
                {"word": "meeting", "start": 1.75, "end": 2.10, "confidence": 0.78},
            ],
        }
    )

    result = parser.parse_message(raw_interim)

    assert result.is_final is False
    assert len(result.words) == 3
    assert result.text_preview == "Namaskar directors meeting"
    assert parser.interim_words_count == 3
    assert parser.finalized_words_count == 0


def test_deduplication_engine_discards_overlapping_finalized_tokens():
    """
    Verify that overlapping streaming frames re-emitting previously finalized tokens
    are discarded, yielding only newly finalized tokens.
    """
    parser = SarvamStreamParser()

    # Packet 1 emits 2 finalized words
    packet_1 = json.dumps(
        {
            "type": "transcript",
            "is_final": True,
            "words": [
                {"word": "Namaskar", "start": 0.62, "end": 1.15, "confidence": 0.98},
                {"word": "directors", "start": 1.18, "end": 1.72, "confidence": 0.95},
            ],
        }
    )

    result_1 = parser.parse_message(packet_1)
    assert len(result_1.words) == 2
    assert [w.word for w in result_1.words] == ["Namaskar", "directors"]

    # Packet 2 overlaps with Packet 1 and appends a new word 'welcome'
    packet_2 = json.dumps(
        {
            "type": "transcript",
            "is_final": True,
            "words": [
                {"word": "Namaskar", "start": 0.62, "end": 1.15, "confidence": 0.98},
                {"word": "directors", "start": 1.18, "end": 1.72, "confidence": 0.95},
                {"word": "welcome", "start": 1.75, "end": 2.20, "confidence": 0.94},
            ],
        }
    )

    result_2 = parser.parse_message(packet_2)
    # Only 'welcome' should be yielded
    assert len(result_2.words) == 1
    assert result_2.words[0].word == "welcome"
    assert result_2.words[0].start == 1.75
    assert result_2.words[0].end == 2.20

    metrics = parser.get_metrics()
    assert metrics["deduplicated_words_count"] == 2
    assert metrics["finalized_words_count"] == 3


def test_token_cleanup_and_punctuation_normalization():
    """Verify trailing and leading punctuation are normalized into clean tokens."""
    parser = SarvamStreamParser()
    raw_payload = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "Namaskar!", "start": 0.0, "end": 0.5},
                {"word": "directors,", "start": 0.6, "end": 1.0},
                {"word": '"agenda";', "start": 1.1, "end": 1.5},
                {"word": "CFO?", "start": 1.6, "end": 2.0},
            ],
        }
    )

    result = parser.parse_message(raw_payload)
    words = [w.word for w in result.words]
    assert words == ["Namaskar", "directors", "agenda", "CFO"]


def test_acoustic_non_speech_tokens_filtered_out():
    """Verify acoustic non-speech markers like <laughter>, [applause] are skipped."""
    parser = SarvamStreamParser()
    raw_payload = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "<laughter>", "start": 0.0, "end": 0.4},
                {"word": "Namaskar", "start": 0.5, "end": 1.0},
                {"word": "[applause]", "start": 1.1, "end": 1.5},
                {"word": "directors", "start": 1.6, "end": 2.0},
                {"word": "[noise]", "start": 2.1, "end": 2.5},
                {"word": "(music)", "start": 2.6, "end": 3.0},
            ],
        }
    )

    result = parser.parse_message(raw_payload)
    words = [w.word for w in result.words]
    assert words == ["Namaskar", "directors"]


def test_time_offset_alignment():
    """Verify cumulative time offset is added to word timestamps for meeting alignment."""
    parser = SarvamStreamParser(time_offset=10.0)
    raw_payload = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "Namaskar", "start": 0.5, "end": 1.2, "confidence": 0.95},
            ],
        }
    )

    result = parser.parse_message(raw_payload)
    assert result.words[0].start == 10.5
    assert result.words[0].end == 11.2

    # Advance time offset dynamically
    parser.advance_time_offset(5.0)
    assert parser.time_offset == 15.0

    raw_payload_2 = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "directors", "start": 0.2, "end": 0.8, "confidence": 0.92},
            ],
        }
    )
    result_2 = parser.parse_message(raw_payload_2)
    assert result_2.words[0].start == 15.2
    assert result_2.words[0].end == 15.8


def test_missing_confidence_defaults_to_one():
    """Verify missing confidence values gracefully default to 1.0."""
    parser = SarvamStreamParser()
    raw_payload = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "EBITDA", "start": 1.0, "end": 1.5},
            ],
        }
    )

    result = parser.parse_message(raw_payload)
    assert result.words[0].confidence == 1.0


def test_malformed_json_graceful_handling():
    """Verify malformed JSON strings, empty inputs, or pings do not crash the parser."""
    parser = SarvamStreamParser()

    # Incomplete JSON
    assert parser.parse_message('{"type": "transcript", "words": [').words == []

    # Non-JSON string
    assert parser.parse_message("RANDOM_CORRUPT_BYTES").words == []

    # Empty string or bytes
    assert parser.parse_message("").words == []
    assert parser.parse_message(b"").words == []

    # Ping / pong / ack frames
    assert parser.parse_message("ping").words == []
    assert parser.parse_message('{"type": "pong"}').words == []
    assert parser.parse_message('{"type": "ack"}').words == []

    # Non-dict JSON
    assert parser.parse_message("[1, 2, 3]").words == []
    assert parser.parse_message('"just a string"').words == []


def test_single_word_event_format():
    """Verify single-word event payload format."""
    parser = SarvamStreamParser()
    raw_single = json.dumps(
        {
            "word": "dividend",
            "start": 2.5,
            "end": 3.1,
            "confidence": 0.97,
            "is_final": True,
        }
    )

    result = parser.parse_message(raw_single)
    assert result.is_final is True
    assert len(result.words) == 1
    assert result.words[0].word == "dividend"
    assert result.words[0].start == 2.5
    assert result.words[0].end == 3.1
    assert result.words[0].confidence == 0.97


def test_parser_reset():
    """Verify reset clears all deduplication states, offsets, and metrics."""
    parser = SarvamStreamParser(time_offset=25.0)
    raw_payload = json.dumps(
        {
            "is_final": True,
            "words": [
                {"word": "Namaskar", "start": 0.0, "end": 1.0},
            ],
        }
    )
    parser.parse_message(raw_payload)
    assert parser.finalized_words_count == 1
    assert parser.time_offset == 25.0

    parser.reset()
    assert parser.time_offset == 0.0
    assert parser.finalized_words_count == 0
    assert parser.deduplicated_words_count == 0

    # Repeating the exact word now works because cache was cleared
    result_after_reset = parser.parse_message(raw_payload)
    assert len(result_after_reset.words) == 1


def test_sarvam_realtime_partial_and_final_with_devanagari_punctuation():
    """Verify Sarvam Realtime WS control events, partial vs final synthesis, and Devanagari purnaviram."""
    parser = SarvamStreamParser(time_offset=2.0)

    # Control events should emit no words
    assert parser.parse_message(json.dumps({"event": "session.begin", "config": {}})).words == []
    assert parser.parse_message(json.dumps({"event": "vad.speech_start", "utterance_idx": 0})).words == []
    assert parser.parse_message(json.dumps({"event": "error", "code": "invalid_model"})).words == []

    # Partial event: is_final=False, not cached in dedup set
    partial_msg = json.dumps({"event": "transcript.partial", "utterance_idx": 0, "text": "हेलो माय नेम"})
    partial_res = parser.parse_message(partial_msg)
    assert partial_res.is_final is False
    assert partial_res.text_preview == "हेलो माय नेम"
    assert parser.get_metrics()["seen_cache_size"] == 0

    # Final event: utterance-level [start_s, end_s] distributed into WordTimestamps + Devanagari '।' stripped
    final_msg = json.dumps({
        "event": "transcript.final",
        "utterance_idx": 0,
        "text": "हेलो, प्रिंस साहू।",
        "start_s": 0.0,
        "end_s": 3.0,
    })
    final_res = parser.parse_message(final_msg)
    assert final_res.is_final is True
    assert [w.word for w in final_res.words] == ["हेलो", "प्रिंस", "साहू"]
    assert final_res.words[0].start == 2.0  # Offset +2.0s applied
    assert final_res.words[-1].end == 5.0
    assert parser.get_metrics()["seen_cache_size"] == 3


def test_sarvam_legacy_ws_data_and_vad_events():
    """Verify Sarvam Legacy /speech-to-text/ws `events` and `data` payload parsing."""
    parser = SarvamStreamParser()

    vad_sig = json.dumps({"type": "events", "data": {"signal_type": "START_SPEECH"}})
    assert parser.parse_message(vad_sig).words == []

    legacy_data = json.dumps({
        "type": "data",
        "data": {
            "transcript": "Our EBITDA grew 14 percent.",
            "timestamps": {
                "words": ["Our", "EBITDA", "grew", "14", "percent."],
                "start_time_seconds": [0.1, 0.3, 0.8, 1.1, 1.4],
                "end_time_seconds": [0.25, 0.75, 1.05, 1.35, 1.8],
            },
        },
    })
    res = parser.parse_message(legacy_data)
    assert res.is_final is True
    assert [w.word for w in res.words] == ["Our", "EBITDA", "grew", "14", "percent"]
    assert res.words[1].start == 0.3
    assert res.words[1].end == 0.75
