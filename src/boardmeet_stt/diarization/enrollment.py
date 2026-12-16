from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

logger = logging.getLogger("diarization_worker.enrollment")

WESPEAKER_EMBEDDING_DIMENSION = 256
LEGACY_EMBEDDING_DIMENSION = 512
EMBEDDING_DIMENSION = LEGACY_EMBEDDING_DIMENSION
SUPPORTED_EMBEDDING_DIMENSIONS: Tuple[int, ...] = (
    WESPEAKER_EMBEDDING_DIMENSION,
    LEGACY_EMBEDDING_DIMENSION,
)
DEFAULT_SIMILARITY_THRESHOLD = 0.75
# Margin between best and second-best cosine scores below which identification is flagged ambiguous
# (aligned with worker TURN_OVERRIDE_MARGIN for WeSpeaker 256-dim cosine spacing)
AMBIGUOUS_MARGIN = 0.08


def is_valid_embedding_vector(vector: Any, expected_dim: Optional[int] = None) -> bool:
    """Return True if vector has supported (or expected) length and finite numeric values."""
    if not isinstance(vector, (list, tuple, np.ndarray)):
        return False
    length = len(vector)
    if expected_dim is not None:
        if length != expected_dim:
            return False
    elif length not in SUPPORTED_EMBEDDING_DIMENSIONS:
        return False
    try:
        arr = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return arr.ndim == 1 and bool(np.all(np.isfinite(arr)))


@dataclass(frozen=True)
class SpeakerMatchResult:
    """Detailed biometric speaker matching result against enrolled board directors."""
    director_id: Optional[str]
    matched_label: str
    score: float
    second_best_score: float
    is_identified: bool
    is_ambiguous: bool
    dimension_mismatches: Tuple[str, ...] = ()


def l2_normalize(vector: Sequence[float]) -> List[float]:
    """
    L2-normalize an embedding vector so its Euclidean norm equals 1.0.
    Raises ValueError if the vector is empty or contains non-finite values.
    """
    if vector is None or len(vector) == 0:
        raise ValueError("Cannot normalize an empty embedding vector.")

    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D embedding vector, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or Inf values.")

    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return [0.0] * len(arr)

    return (arr / norm).astype(np.float32).tolist()


def average_embeddings(vectors: Sequence[Sequence[float]]) -> List[float]:
    """
    L2-normalize each embedding individually, compute their centroid average,
    and L2-normalize the resulting 512-dim vector.
    """
    if vectors is None or len(vectors) == 0:
        raise ValueError("At least one embedding vector is required for averaging.")

    normalized_rows: List[np.ndarray] = []
    expected_dim: Optional[int] = None

    for vec in vectors:
        normed = np.asarray(l2_normalize(vec), dtype=np.float64)
        if float(np.linalg.norm(normed)) == 0.0:
            raise ValueError("Zero-norm embedding cannot contribute to averaged voice profile.")
        if expected_dim is None:
            expected_dim = len(normed)
        elif len(normed) != expected_dim:
            raise ValueError(
                f"Inconsistent embedding dimensions during averaging: "
                f"expected {expected_dim}, got {len(normed)}."
            )
        normalized_rows.append(normed)

    centroid = np.mean(np.stack(normalized_rows, axis=0), axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    if centroid_norm == 0.0:
        raise ValueError("Averaged embedding collapsed to a zero-norm vector.")

    return (centroid / centroid_norm).astype(np.float32).tolist()


def compute_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two voice embedding vectors safely."""
    if vec_a is None or vec_b is None or len(vec_a) == 0 or len(vec_b) == 0:
        return 0.0

    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)

    if a.shape != b.shape or a.ndim != 1:
        logger.warning(f"Embedding shape mismatch in cosine similarity: {a.shape} vs {b.shape}.")
        return 0.0

    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        logger.warning("Non-finite values (NaN/Inf) encountered in cosine similarity computation.")
        return 0.0

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, sim))


def match_speaker_detailed(
    speaker_embedding: Sequence[float],
    enrolled_directors: Sequence[Dict[str, Any]],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ambiguity_margin: float = AMBIGUOUS_MARGIN,
    default_label: str = "Unidentified Speaker",
) -> SpeakerMatchResult:
    """
    Match an extracted voice embedding against enrolled active directors and return
    structured identity, best/second-best cosine scores, and ambiguity status.
    """
    if speaker_embedding is None or len(speaker_embedding) == 0 or enrolled_directors is None or len(enrolled_directors) == 0:
        return SpeakerMatchResult(
            director_id=None,
            matched_label=default_label,
            score=0.0,
            second_best_score=0.0,
            is_identified=False,
            is_ambiguous=False,
        )

    probe = np.asarray(speaker_embedding, dtype=np.float64)
    if probe.ndim != 1 or not np.all(np.isfinite(probe)) or float(np.linalg.norm(probe)) == 0.0:
        logger.warning("Invalid speaker embedding passed to matcher; returning unidentified.")
        return SpeakerMatchResult(
            director_id=None,
            matched_label=default_label,
            score=0.0,
            second_best_score=0.0,
            is_identified=False,
            is_ambiguous=False,
        )

    expected_dim = len(probe)
    best_score = -1.0
    second_best_score = -1.0
    best_director_id: Optional[str] = None
    best_label = default_label
    mismatched_directors: List[str] = []

    for director in enrolled_directors:
        if director.get("is_active") is False:
            continue

        db_vec = director.get("voice_embedding")
        if db_vec is None:
            continue
        if len(db_vec) != expected_dim:
            dir_name = str(director.get("name") or director.get("_id") or "Unknown")
            mismatched_directors.append(f"{dir_name} ({len(db_vec)}-dim)")
            continue

        score = compute_cosine_similarity(speaker_embedding, db_vec)
        if score > best_score:
            second_best_score = best_score
            best_score = score
            name = str(director.get("name") or "Unknown").strip()
            designation = str(director.get("designation") or "").strip()
            best_label = f"{name} ({designation})" if designation else name
            raw_id = director.get("_id")
            best_director_id = str(raw_id) if raw_id is not None else None
        elif score > second_best_score:
            second_best_score = score

    if mismatched_directors:
        logger.warning(
            f"Skipped {len(mismatched_directors)} director profile(s) with incompatible embedding "
            f"dimensions vs active {expected_dim}-dim model (re-enrollment required): "
            + ", ".join(mismatched_directors)
        )

    clamped_best = max(best_score, 0.0)
    clamped_second = max(second_best_score, 0.0)
    is_identified = best_score >= threshold
    is_ambiguous = bool(
        is_identified
        and second_best_score >= 0.0
        and (best_score - second_best_score) < ambiguity_margin
    )

    if is_ambiguous:
        logger.warning(
            f"Ambiguous speaker match for '{best_label}': best={best_score:.3f}, "
            f"runner_up={second_best_score:.3f} (margin < {ambiguity_margin:.2f})."
        )

    return SpeakerMatchResult(
        director_id=best_director_id if is_identified else None,
        matched_label=best_label if is_identified else default_label,
        score=clamped_best,
        second_best_score=clamped_second,
        is_identified=is_identified,
        is_ambiguous=is_ambiguous,
        dimension_mismatches=tuple(mismatched_directors),
    )


def match_speaker_to_directors(
    speaker_embedding: List[float],
    enrolled_directors: List[Dict],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> Tuple[str, float]:
    """
    Match an extracted speaker voice embedding against enrolled directors.
    Returns ('Name (Designation)', similarity) if score >= threshold, else ('Unidentified Speaker', score).
    """
    result = match_speaker_detailed(
        speaker_embedding=speaker_embedding,
        enrolled_directors=enrolled_directors,
        threshold=threshold,
    )
    return result.matched_label, result.score
