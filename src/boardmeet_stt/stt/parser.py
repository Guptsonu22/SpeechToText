import json
import logging
import re
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from boardmeet_stt.schemas.schemas import StreamParseResult, WordTimestamp

logger = logging.getLogger("stt_gateway.parser")

# Regex to detect acoustic non-speech tokens like <laughter>, [noise], (applause), etc.
ACOUSTIC_TOKEN_PATTERN = re.compile(r"^[<\[(][^>\])]+[>\])]$")

# Punctuation marks stripped from start/end of individual tokens (including Devanagari danda)
PUNCTUATION_STRIP = '.,!?:;"\'()[]{}~`-_।॥‘’“”'

IGNORE_EVENT_NAMES = frozenset({
    "ping",
    "pong",
    "ack",
    "heartbeat",
    "session.begin",
    "session.end",
    "vad.speech_start",
    "vad.speech_end",
    "events",
})


class SarvamStreamParser:
    """
    Real-time Word Timestamp Event Parser & Deduplication Engine (Phase 2.2+):
    Parses streaming JSON events from Sarvam AI WebSockets:
    1. Standard / Custom WS word-array & single-word payloads (`words: [...]`)
    2. Sarvam Realtime Streaming (`/speech-to-text-realtime/ws`):
       - `event: "transcript.partial"` (interim)
       - `event: "transcript.final"` with `text`, `start_s`, `end_s`
    3. Sarvam Legacy WS (`/speech-to-text/ws`):
       - `type: "data"` with `data.transcript`, `data.timestamps`, `data.metrics.audio_duration`

    Supports interim vs final differentiation, Devanagari/English punctuation cleanup,
    acoustic non-speech filtering, O(1) sliding-window deduplication, and cumulative time offset.
    """

    def __init__(
        self,
        time_offset: float = 0.0,
        max_dedup_history: int = 2000,
    ):
        self.time_offset: float = max(0.0, float(time_offset))
        self.max_dedup_history: int = max_dedup_history

        # Fast O(1) deduplication cache with bounded memory
        self._seen_set: Set[Tuple[str, float, float]] = set()
        self._seen_queue: Deque[Tuple[str, float, float]] = deque(maxlen=max_dedup_history)

        # Telemetry metrics
        self.total_messages_parsed: int = 0
        self.finalized_words_count: int = 0
        self.interim_words_count: int = 0
        self.deduplicated_words_count: int = 0

    def set_time_offset(self, offset: float) -> None:
        """Sets the absolute cumulative time offset in seconds."""
        self.time_offset = max(0.0, float(offset))

    def advance_time_offset(self, delta: float) -> None:
        """Advances the cumulative time offset by delta seconds."""
        self.time_offset += max(0.0, float(delta))

    def reset(self) -> None:
        """Resets all internal deduplication caches, offsets, and telemetry counters."""
        self._seen_set.clear()
        self._seen_queue.clear()
        self.time_offset = 0.0
        self.total_messages_parsed = 0
        self.finalized_words_count = 0
        self.interim_words_count = 0
        self.deduplicated_words_count = 0
        logger.debug("SarvamStreamParser state reset.")

    def is_acoustic_token(self, token: str) -> bool:
        """
        Detects whether a token is an acoustic artifact/non-speech sound
        (e.g., <laughter>, [applause], [noise], (music)).
        """
        clean = token.strip()
        if not clean:
            return True
        return bool(ACOUSTIC_TOKEN_PATTERN.match(clean))

    def clean_word(self, word_raw: str) -> str:
        """
        Normalizes token string by stripping extraneous whitespace and edge punctuation
        while preserving internal word characters (e.g. 'directors,' -> 'directors').
        """
        if not word_raw:
            return ""
        return word_raw.strip().strip(PUNCTUATION_STRIP)

    def _synthesize_words_from_text(
        self,
        text: str,
        start_s: float,
        end_s: float,
        confidence: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """
        Distribute utterance interval [start_s, end_s] proportionally across tokens
        when Sarvam returns utterance-level text timestamps without a per-word array.
        """
        raw_tokens = [tok for tok in text.split() if tok.strip() and not self.is_acoustic_token(tok)]
        cleaned_tokens = []
        for tok in raw_tokens:
            cleaned = self.clean_word(tok)
            if cleaned:
                cleaned_tokens.append(cleaned)

        if not cleaned_tokens:
            return []

        total_span = max(0.0, float(end_s) - float(start_s))
        if total_span <= 0.0:
            total_span = len(cleaned_tokens) * 0.25

        total_chars = sum(len(t) for t in cleaned_tokens) or len(cleaned_tokens)
        cursor = float(start_s)
        synthesized: List[Dict[str, Any]] = []

        for tok in cleaned_tokens:
            portion = (len(tok) / total_chars) * total_span
            w_start = round(cursor, 3)
            w_end = round(cursor + portion, 3)
            synthesized.append({
                "word": tok,
                "start": w_start,
                "end": max(w_start, w_end),
                "confidence": confidence,
            })
            cursor += portion

        return synthesized

    def _extract_legacy_sarvam_words(self, data_block: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
        """Parse legacy `/speech-to-text/ws` `data` object into word dicts and text preview."""
        transcript = str(data_block.get("transcript", "") or "").strip()
        timestamps = data_block.get("timestamps")
        raw_items: List[Dict[str, Any]] = []

        if isinstance(timestamps, dict):
            ts_words = timestamps.get("words") or []
            starts = timestamps.get("start_time_seconds") or []
            ends = timestamps.get("end_time_seconds") or []
            for idx, w in enumerate(ts_words):
                s_val = starts[idx] if idx < len(starts) else 0.0
                e_val = ends[idx] if idx < len(ends) else s_val
                raw_items.append({"word": w, "start": s_val, "end": e_val, "confidence": 1.0})

        if not raw_items and transcript:
            metrics = data_block.get("metrics") or {}
            audio_dur = float(metrics.get("audio_duration", 0.0) or 0.0)
            raw_items = self._synthesize_words_from_text(transcript, 0.0, audio_dur)

        return raw_items, transcript

    def parse_message(self, raw_json_str: str | bytes) -> StreamParseResult:
        """
        Parses a raw WebSocket JSON message from Sarvam AI.

        Args:
            raw_json_str: Raw JSON payload string or bytes.

        Returns:
            StreamParseResult containing is_final, deduplicated words, and preview text.
        """
        if not raw_json_str:
            return StreamParseResult(is_final=False, words=[], text_preview="")

        if isinstance(raw_json_str, bytes):
            try:
                raw_json_str = raw_json_str.decode("utf-8")
            except UnicodeDecodeError:
                logger.warning("Failed to decode binary message as UTF-8.")
                return StreamParseResult(is_final=False, words=[], text_preview="")

        stripped = raw_json_str.strip()
        if not stripped:
            return StreamParseResult(is_final=False, words=[], text_preview="")

        if stripped.lower() in IGNORE_EVENT_NAMES:
            return StreamParseResult(is_final=False, words=[], text_preview="")

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            logger.debug(f"Ignoring malformed JSON message from Sarvam: {exc} -> {stripped[:80]}")
            return StreamParseResult(is_final=False, words=[], text_preview="")

        if not isinstance(payload, dict):
            return StreamParseResult(is_final=False, words=[], text_preview="")

        msg_type = str(payload.get("type", "")).lower()
        event_name = str(payload.get("event", "")).lower()

        if event_name == "error" or msg_type == "error":
            logger.error(f"[Sarvam STT] Remote error payload received: {payload}")
            return StreamParseResult(is_final=False, words=[], text_preview="")

        if msg_type in IGNORE_EVENT_NAMES or event_name in IGNORE_EVENT_NAMES:
            return StreamParseResult(is_final=False, words=[], text_preview="")

        self.total_messages_parsed += 1

        # Determine finality across both standard, Sarvam Realtime, and Sarvam Legacy formats
        is_final = bool(
            payload.get("is_final") is True
            or payload.get("final") is True
            or msg_type in ("final", "final_transcript", "completed", "data")
            or event_name in ("transcript.final", "final")
        )

        # Extract raw word items and explicit text preview cleanly per protocol format
        raw_word_items: List[Dict[str, Any]] = []
        explicit_text_preview: Optional[str] = None

        if event_name in ("transcript.partial", "transcript.final"):
            text_val = str(payload.get("text", "") or "").strip()
            explicit_text_preview = text_val
            if isinstance(payload.get("words"), list):
                raw_word_items = [w for w in payload["words"] if isinstance(w, dict)]
            elif text_val:
                start_s = float(payload.get("start_s", 0.0) or 0.0)
                end_s = float(payload.get("end_s", start_s) or start_s)
                raw_word_items = self._synthesize_words_from_text(text_val, start_s, end_s)
        elif msg_type == "data" and isinstance(payload.get("data"), dict):
            raw_word_items, explicit_text_preview = self._extract_legacy_sarvam_words(payload["data"])
        elif isinstance(payload.get("words"), list):
            raw_word_items = [w for w in payload["words"] if isinstance(w, dict)]
        elif "word" in payload and "start" in payload:
            raw_word_items = [payload]

        parsed_words: List[WordTimestamp] = []

        for item in raw_word_items:
            raw_token = str(item.get("word", "")).strip()
            if not raw_token or self.is_acoustic_token(raw_token):
                continue

            clean_token = self.clean_word(raw_token)
            if not clean_token:
                continue

            try:
                raw_start = float(item.get("start", 0.0))
            except (ValueError, TypeError):
                raw_start = 0.0

            try:
                raw_end = float(item.get("end", raw_start))
            except (ValueError, TypeError):
                raw_end = raw_start

            start_ts = max(0.0, round(raw_start + self.time_offset, 3))
            end_ts = max(start_ts, round(raw_end + self.time_offset, 3))

            conf_val = item.get("confidence")
            if conf_val is None:
                confidence = 1.0
            else:
                try:
                    confidence = max(0.0, min(1.0, float(conf_val)))
                except (ValueError, TypeError):
                    confidence = 1.0

            speaker = item.get("speaker")
            if speaker is not None:
                speaker = str(speaker).strip() or None

            word_obj = WordTimestamp(
                word=clean_token,
                start=start_ts,
                end=end_ts,
                confidence=round(confidence, 3),
                speaker=speaker,
            )

            if is_final:
                dedup_key = (clean_token.lower(), round(start_ts, 2), round(end_ts, 2))
                if dedup_key in self._seen_set:
                    self.deduplicated_words_count += 1
                    continue

                if len(self._seen_queue) == self._seen_queue.maxlen:
                    oldest_key = self._seen_queue.popleft()
                    self._seen_set.discard(oldest_key)

                self._seen_set.add(dedup_key)
                self._seen_queue.append(dedup_key)
                parsed_words.append(word_obj)
            else:
                parsed_words.append(word_obj)

        if is_final:
            self.finalized_words_count += len(parsed_words)
        else:
            self.interim_words_count += len(parsed_words)

        if explicit_text_preview is not None:
            text_preview = explicit_text_preview
        elif payload.get("transcript"):
            text_preview = str(payload["transcript"]).strip()
        elif payload.get("text"):
            text_preview = str(payload["text"]).strip()
        else:
            text_preview = " ".join(w.word for w in parsed_words)

        return StreamParseResult(
            is_final=is_final,
            words=parsed_words,
            text_preview=text_preview,
        )

    def get_metrics(self) -> Dict[str, Any]:
        """Returns parser operational and deduplication metrics."""
        return {
            "total_messages_parsed": self.total_messages_parsed,
            "finalized_words_count": self.finalized_words_count,
            "interim_words_count": self.interim_words_count,
            "deduplicated_words_count": self.deduplicated_words_count,
            "seen_cache_size": len(self._seen_set),
            "time_offset_s": self.time_offset,
        }
