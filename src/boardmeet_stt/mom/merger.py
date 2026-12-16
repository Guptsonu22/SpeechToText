import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from boardmeet_stt.schemas.schemas import MoMBlock, SpeakerSegment, WordTimestamp

logger = logging.getLogger("mom_engine.merger")

_PUNCTUATION_ONLY_RE = re.compile(r"^[\s\.,\?!;:\-\u2014\u2013\"'()\[\]\u0964\u0965]+$")
_LABEL_DESIGNATION_RE = re.compile(r"^(.+?)\s*\(([^()]+)\)\s*$")
_RAW_SPEAKER_CODE_RE = re.compile(r"^SPEAKER_\d+$", re.IGNORECASE)


def _format_time(seconds: float) -> str:
    """Format elapsed seconds into MM:SS string cleanly."""
    safe_sec = max(0.0, float(seconds))
    mins = int(safe_sec // 60)
    secs = int(safe_sec % 60)
    return f"{mins:02d}:{secs:02d}"


def _parse_mmss_to_seconds(mmss: str) -> float:
    """Parse MM:SS formatted timestamp back to seconds."""
    try:
        parts = mmss.strip().split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    except (ValueError, TypeError):
        pass
    return 0.0


def _split_speaker_label(raw_label: str) -> Tuple[str, Optional[str]]:
    """
    Split labels formatted as 'Name (Designation)' while ignoring acoustic cluster
    labels such as 'Unidentified Speaker (SPEAKER_01)'.
    """
    cleaned = (raw_label or "").strip() or "Unidentified Speaker"
    match = _LABEL_DESIGNATION_RE.match(cleaned)
    if not match:
        return cleaned, None

    name_part = match.group(1).strip()
    paren_part = match.group(2).strip()
    if not name_part or _RAW_SPEAKER_CODE_RE.match(paren_part) or name_part.lower().startswith("unidentified speaker"):
        return cleaned, None
    return name_part, paren_part


def _resolve_speaker_identity(
    raw_speaker_id: str,
    director_designations: Optional[Dict[str, str]] = None,
    extract_designation: bool = False,
) -> Tuple[str, Optional[str]]:
    """
    Resolve display speaker_name and designation.
    Preserves raw speaker_id in speaker_name unless `director_designations` or
    `extract_designation=True` requests stripping embedded '(Designation)'.
    """
    raw_label = (raw_speaker_id or "").strip() or "Unidentified Speaker"
    base_name, parsed_designation = _split_speaker_label(raw_label)

    matched_designation: Optional[str] = None
    if director_designations:
        if raw_label in director_designations:
            matched_designation = director_designations[raw_label]
        elif base_name in director_designations:
            matched_designation = director_designations[base_name]
        else:
            lowered_map = {k.strip().lower(): v for k, v in director_designations.items()}
            matched_designation = lowered_map.get(raw_label.lower()) or lowered_map.get(base_name.lower())

    designation = matched_designation or parsed_designation
    if director_designations is not None or extract_designation:
        return base_name, designation
    return raw_label, designation


def _join_block_words(words: List[WordTimestamp]) -> str:
    """Join words cleanly without inserting stray spaces before punctuation tokens."""
    parts: List[str] = []
    for word in words:
        token = word.word.strip()
        if not token:
            continue
        if parts and _PUNCTUATION_ONLY_RE.match(token) and token[0] in ".,?!;:\u0964\u0965)]":
            parts[-1] = f"{parts[-1]}{token}"
        else:
            parts.append(token)
    return " ".join(parts)


def _find_best_speaker_for_word(
    word: WordTimestamp,
    speaker_segments: List[SpeakerSegment],
    max_gap_sec: float,
) -> str:
    """
    Assign speaker to a word by maximum temporal overlap, falling back to nearest
    segment within `max_gap_sec` (handling point timestamps and small VAD gaps).
    """
    if not speaker_segments:
        return "Unidentified Speaker"

    w_start = float(word.start)
    w_end = max(w_start, float(word.end))
    w_mid = (w_start + w_end) / 2.0

    best_speaker = "Unidentified Speaker"
    best_overlap = 0.0
    best_mid_dist = float("inf")
    for seg in speaker_segments:
        seg_start = float(seg.start)
        seg_end = max(seg_start, float(seg.end))
        overlap = max(0.0, min(w_end, seg_end) - max(w_start, seg_start))
        if overlap > 0.0:
            seg_mid = (seg_start + seg_end) / 2.0
            mid_dist = abs(w_mid - seg_mid)
            if overlap > best_overlap + 1e-9 or (
                abs(overlap - best_overlap) <= 1e-9 and mid_dist < best_mid_dist
            ):
                best_overlap = overlap
                best_mid_dist = mid_dist
                best_speaker = seg.speaker_id

    if best_overlap > 0.0:
        return best_speaker

    # Zero-overlap boundary/point fallback: locate segment with minimal temporal gap
    nearest_seg: Optional[SpeakerSegment] = None
    min_gap = float("inf")
    min_mid_dist = float("inf")

    for seg in speaker_segments:
        seg_start = float(seg.start)
        seg_end = max(seg_start, float(seg.end))
        if w_end >= seg_start and w_start <= seg_end:
            gap = 0.0
        else:
            gap = max(seg_start - w_end, w_start - seg_end)
        seg_mid = (seg_start + seg_end) / 2.0
        mid_dist = abs(w_mid - seg_mid)

        if gap < min_gap - 1e-9 or (abs(gap - min_gap) <= 1e-9 and mid_dist < min_mid_dist):
            min_gap = gap
            min_mid_dist = mid_dist
            nearest_seg = seg

    if nearest_seg is not None and min_gap <= max(0.0, max_gap_sec):
        return nearest_seg.speaker_id

    # If still unassigned, check whether word is enclosed in a short pause between two turns of the SAME speaker
    left_seg: Optional[SpeakerSegment] = None
    right_seg: Optional[SpeakerSegment] = None
    for seg in speaker_segments:
        seg_start = float(seg.start)
        seg_end = max(seg_start, float(seg.end))
        if seg_end <= w_mid and (left_seg is None or seg_end > float(left_seg.end)):
            left_seg = seg
        if seg_start >= w_mid and (right_seg is None or seg_start < float(right_seg.start)):
            right_seg = seg

    if (
        left_seg is not None
        and right_seg is not None
        and left_seg.speaker_id == right_seg.speaker_id
        and not left_seg.speaker_id.lower().startswith("unidentified speaker")
    ):
        inter_gap = float(right_seg.start) - float(left_seg.end)
        if inter_gap <= max(max_gap_sec * 2.0, 2.5):
            return left_seg.speaker_id

    return "Unidentified Speaker"


def merge_words_and_speakers(
    words: List[WordTimestamp],
    speaker_segments: List[SpeakerSegment],
    director_designations: Optional[Dict[str, str]] = None,
    max_gap_sec: float = 1.5,
    extract_designation: bool = False,
) -> List[MoMBlock]:
    """
    Overlap Alignment Algorithm:
    Assigns each word from Sarvam STT to the Pyannote speaker segment with
    maximum temporal overlap (with nearest-segment fallback and punctuation
    smoothing), then groups consecutive words by speaker into MoMBlocks.
    """
    if not words:
        return []

    prev_assigned_speaker: Optional[str] = None
    for word in words:
        token = word.word.strip()
        if token and _PUNCTUATION_ONLY_RE.match(token) and prev_assigned_speaker is not None:
            assigned_speaker = prev_assigned_speaker
        else:
            assigned_speaker = _find_best_speaker_for_word(
                word,
                speaker_segments=speaker_segments,
                max_gap_sec=max_gap_sec,
            )
        word.speaker = assigned_speaker
        prev_assigned_speaker = assigned_speaker

    blocks: List[MoMBlock] = []
    current_raw_speaker: Optional[str] = None
    current_words: List[WordTimestamp] = []

    def _flush_block(raw_speaker: str, block_words: List[WordTimestamp]) -> None:
        text_joined = _join_block_words(block_words)
        if not text_joined:
            return
        speaker_name, designation = _resolve_speaker_identity(
            raw_speaker,
            director_designations=director_designations,
            extract_designation=extract_designation,
        )
        block_start = min(float(w.start) for w in block_words)
        block_end = max(max(float(w.start), float(w.end)) for w in block_words)
        blocks.append(
            MoMBlock(
                speaker_name=speaker_name,
                designation=designation,
                start_time=_format_time(block_start),
                end_time=_format_time(block_end),
                text=text_joined,
                words=block_words,
            )
        )

    for word in words:
        if not word.word.strip():
            continue
        raw_speaker = word.speaker or "Unidentified Speaker"
        if raw_speaker != current_raw_speaker:
            if current_words and current_raw_speaker is not None:
                _flush_block(current_raw_speaker, current_words)
            current_raw_speaker = raw_speaker
            current_words = [word]
        else:
            current_words.append(word)

    if current_words and current_raw_speaker is not None:
        _flush_block(current_raw_speaker, current_words)

    return blocks


def compute_speaker_summary(
    blocks: List[MoMBlock],
    segments: Optional[List[SpeakerSegment]] = None,
    director_designations: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """
    Aggregate per-speaker talk time, turn count, word count, and average confidence
    from aligned MoMBlocks and optional acoustic SpeakerSegments.
    """
    stats: Dict[str, Dict[str, Any]] = {}

    def _ensure_entry(display_name: str, designation: Optional[str]) -> Dict[str, Any]:
        key = display_name.lower()
        if key not in stats:
            stats[key] = {
                "speaker_name": display_name,
                "designation": designation,
                "talk_time_sec": 0.0,
                "turns_count": 0,
                "words_count": 0,
                "_confidence_sum": 0.0,
                "_confidence_count": 0,
                "_has_segment_time": False,
            }
        elif designation and not stats[key]["designation"]:
            stats[key]["designation"] = designation
        return stats[key]

    if segments:
        for seg in segments:
            name, desig = _resolve_speaker_identity(
                seg.speaker_id,
                director_designations=director_designations,
                extract_designation=True,
            )
            entry = _ensure_entry(name, desig)
            entry["talk_time_sec"] += max(0.0, float(seg.end) - float(seg.start))
            entry["_has_segment_time"] = True
            if seg.confidence is not None:
                entry["_confidence_sum"] += float(seg.confidence)
                entry["_confidence_count"] += 1

    normalize_blocks = bool(segments is not None or director_designations)
    for block in blocks:
        name, desig = _resolve_speaker_identity(
            block.speaker_name,
            director_designations=director_designations,
            extract_designation=normalize_blocks,
        )
        entry = _ensure_entry(name, block.designation or desig)
        entry["turns_count"] += 1
        word_count = len(block.words) if block.words else len(block.text.split())
        entry["words_count"] += word_count
        if not entry["_has_segment_time"]:
            if block.words:
                duration = max(0.0, float(block.words[-1].end) - float(block.words[0].start))
            else:
                duration = max(
                    0.0,
                    _parse_mmss_to_seconds(block.end_time) - _parse_mmss_to_seconds(block.start_time),
                )
            entry["talk_time_sec"] += duration

    summary: List[Dict[str, Any]] = []
    for entry in stats.values():
        avg_conf = (
            round(entry["_confidence_sum"] / entry["_confidence_count"], 4)
            if entry["_confidence_count"] > 0
            else None
        )
        summary.append(
            {
                "speaker_name": entry["speaker_name"],
                "designation": entry["designation"],
                "talk_time_sec": round(entry["talk_time_sec"], 2),
                "turns_count": entry["turns_count"],
                "words_count": entry["words_count"],
                "avg_confidence": avg_conf,
            }
        )

    summary.sort(key=lambda item: (item["talk_time_sec"], item["words_count"]), reverse=True)
    return summary
