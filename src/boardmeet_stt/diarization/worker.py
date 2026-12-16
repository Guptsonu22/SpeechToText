"""
Phase 3.3 — Pyannote Diarization Worker

Five-stage offline diarization pipeline:
  Stage 1: Safe audio load & thread offload
  Stage 2: Acoustic diarization (pyannote/speaker-diarization-3.1)
  Stage 3: Overlap exclusion & clean turn pooling
  Stage 4: Director biometric resolution via cosine similarity
  Stage 5: Smoothing & segment cleanup (merge small gaps, drop artifacts)
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymongo import ReturnDocument

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from boardmeet_stt.core.config import settings
from boardmeet_stt.core.db import db_manager
from boardmeet_stt.diarization.embedder import (
    AudioTensorLoader,
    get_speaker_embedder,
    resolve_similarity_threshold,
)
from boardmeet_stt.diarization.enrollment import (
    compute_cosine_similarity,
    match_speaker_detailed,
    match_speaker_to_directors,
)
from boardmeet_stt.mom.merger import merge_words_and_speakers
from boardmeet_stt.schemas.schemas import MeetingStatus, SpeakerSegment, WordTimestamp

logger = logging.getLogger("diarization_worker")

# Tunable constants
MIN_TURN_DURATION_SEC = 0.80       # Minimum solo turn length for embedding extraction
MIN_TURN_REFINE_SEC = 0.60         # Minimum solo turn duration for interjection / mixed-cluster refinement
MIN_TURN_REFINE_RMS = 0.008        # Minimum normalized float32 RMS (~ -42 dBFS) to skip breath/click artifacts
MAX_POOL_DURATION_SEC = 25.0       # Cap pooled audio per speaker cluster
MIN_SEGMENT_DURATION_SEC = 0.25    # Drop segments shorter than this (cough/breath artifacts)
MERGE_GAP_THRESHOLD_SEC = 0.75     # Merge consecutive same-speaker segments across natural pauses
TURN_OVERRIDE_MARGIN = 0.08        # Margin required to split a solo turn away from its cluster director
TARGET_SAMPLE_RATE = 16000


class DiarizationWorker:
    """
    Offline-ready GPU Pyannote Diarization Worker.
    Runs pyannote/speaker-diarization-3.1 on a completed meeting WAV,
    matches speaker vectors against MongoDB director embeddings,
    and returns labeled SpeakerSegment list.
    """

    def __init__(self):
        self.hf_token = settings.HF_TOKEN
        self.threshold = settings.COSINE_SIMILARITY_THRESHOLD
        self._default_threshold_ref = settings.COSINE_SIMILARITY_THRESHOLD
        self._pipeline: Any = None
        self._pipeline_lock = threading.Lock()
        self._is_ready = False
        self._last_init_error: Optional[str] = None
        self._device: Any = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if torch is not None
            else "cpu"
        )

    def initialize_pipeline(self) -> None:
        """Loads Pyannote Pipeline (GPU if available, fallback CPU)."""
        with self._pipeline_lock:
            if self._pipeline is not None:
                self._is_ready = True
                self._last_init_error = None
                return

            if torch is None:
                self._last_init_error = (
                    "PyTorch ('torch') is not installed in this container; install boardmeet-stt[worker] "
                    "to enable Pyannote diarization."
                )
                logger.warning(self._last_init_error)
                self._is_ready = False
                return

            if not self.hf_token:
                self._last_init_error = (
                    "HF_TOKEN is not configured in .env; cannot load gated Pyannote models."
                )
                logger.warning(
                    "HF_TOKEN not set. Diarization pipeline cannot load gated models. "
                    "Will return empty segments."
                )
                self._is_ready = False
                return

            logger.info("Initializing Pyannote 3.1 Diarization Pipeline...")
            try:
                from pyannote.audio import Pipeline

                try:
                    self._pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        token=self.hf_token,
                    )
                except TypeError:
                    self._pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        use_auth_token=self.hf_token,
                    )
                self._pipeline.to(self._device)
                self._apply_pipeline_hyperparameters(self._pipeline)
                self._is_ready = True
                self._last_init_error = None
                logger.info(
                    f"Diarization pipeline loaded on device='{self._device}'."
                )
            except Exception as exc:
                self._last_init_error = str(exc)
                logger.error(f"Failed to load diarization pipeline: {exc}", exc_info=True)
                self._is_ready = False

    async def diarize_audio(
        self,
        audio_file_path: str,
        directors: Optional[List[Dict[str, Any]]] = None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        org_id: Optional[str] = None,
    ) -> List[SpeakerSegment]:
        """
        Runs full 5-stage diarization on meeting WAV and returns labeled segments.

        Args:
            audio_file_path: Path to the meeting_<id>.wav file.
            directors: Pre-fetched list of director docs with voice_embedding.
                       If None, loads from MongoDB.
        Returns:
            List of SpeakerSegment with speaker_id resolved to director names
            where cosine similarity >= threshold.
        """
        if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
            raise ValueError(f"min_speakers ({min_speakers}) cannot exceed max_speakers ({max_speakers}).")

        logger.info(f"Running diarization on: {audio_file_path}")
        wav_path = Path(audio_file_path)
        if not wav_path.is_file():
            logger.error(f"Audio file not found: {audio_file_path}")
            return []

        # Ensure pipeline is initialized without blocking the async event loop
        if not self._is_ready:
            await asyncio.to_thread(self.initialize_pipeline)
        if not self._is_ready or self._pipeline is None:
            logger.warning("Diarization pipeline not available. Returning empty segments.")
            return []

        # -------------------------------------------------------------------
        # Stage 1: Safe Audio Load & Thread Offload
        # -------------------------------------------------------------------
        logger.info("[Stage 1] Loading audio and running pipeline inference...")
        try:
            audio_dict, audio_duration = await asyncio.to_thread(
                AudioTensorLoader.load_wav_as_tensor, wav_path
            )
        except Exception as exc:
            logger.error(f"Failed to load audio: {exc}", exc_info=True)
            return []

        waveform = audio_dict["waveform"]
        sample_rate = audio_dict["sample_rate"]
        logger.info(f"Audio loaded: {audio_duration:.2f}s, {sample_rate}Hz")

        # -------------------------------------------------------------------
        # Stage 2: Acoustic Diarization (run in thread to avoid blocking event loop)
        # -------------------------------------------------------------------
        try:
            annotation = await asyncio.to_thread(
                self._run_pipeline_inference,
                waveform,
                sample_rate,
                num_speakers,
                min_speakers,
                max_speakers,
            )
        except Exception as exc:
            logger.error(f"Pipeline inference failed: {exc}", exc_info=True)
            return []

        if annotation is None:
            logger.warning("Pipeline returned no annotation.")
            return []

        # Extract all tracks: list of (segment, track_id, speaker_label)
        all_tracks = list(annotation.itertracks(yield_label=True))
        if not all_tracks:
            logger.warning("No speaker tracks found in annotation.")
            return []

        logger.info(f"[Stage 2] Found {len(all_tracks)} raw tracks across speakers.")

        # -------------------------------------------------------------------
        # Stage 3: Overlap Exclusion & Clean Turn Pooling
        # -------------------------------------------------------------------
        logger.info("[Stage 3] Filtering overlaps and pooling clean turns...")
        overlapping_intervals = self._find_overlapping_intervals(annotation)
        speaker_turns = self._collect_clean_turns(
            all_tracks, overlapping_intervals, waveform, sample_rate
        )

        # -------------------------------------------------------------------
        # Stage 4: Director Biometric Resolution
        # -------------------------------------------------------------------
        logger.info("[Stage 4] Matching speakers to enrolled directors...")
        if directors is None:
            directors = await self._load_directors_from_db(org_id=org_id)

        embedder = await asyncio.to_thread(get_speaker_embedder)
        explicit_threshold = (
            None
            if self.threshold == getattr(self, "_default_threshold_ref", settings.COSINE_SIMILARITY_THRESHOLD)
            else self.threshold
        )
        active_threshold = resolve_similarity_threshold(embedder, explicit_threshold=explicit_threshold)
        speaker_name_map: Dict[str, Tuple[str, float]] = {}
        cluster_embeddings: Dict[str, List[float]] = {}
        cluster_durations: Dict[str, float] = {}
        for seg, _track, lbl in all_tracks:
            cluster_durations[lbl] = cluster_durations.get(lbl, 0.0) + max(0.0, float(seg.end) - float(seg.start))

        for speaker_label, clean_slices in speaker_turns.items():
            if not clean_slices:
                speaker_name_map[speaker_label] = (
                    f"Unidentified Speaker ({speaker_label})", 0.0
                )
                continue

            # Extract embeddings off-thread from clean solo turns and compute normalized centroid
            try:
                pooled_embedding = await asyncio.to_thread(
                    self._extract_cluster_embedding, embedder, clean_slices
                )
            except Exception as exc:
                logger.warning(
                    f"Embedding extraction failed for {speaker_label}: {exc}"
                )
                speaker_name_map[speaker_label] = (
                    f"Unidentified Speaker ({speaker_label})", 0.0
                )
                continue

            cluster_embeddings[speaker_label] = pooled_embedding

            # Match against directors using calibrated embedder threshold
            if directors:
                match_res = match_speaker_detailed(
                    pooled_embedding, directors, threshold=active_threshold
                )
                matched_name = (
                    match_res.matched_label
                    if match_res.is_identified
                    else f"Unidentified Speaker ({speaker_label})"
                )
                speaker_name_map[speaker_label] = (matched_name, match_res.score)
            else:
                speaker_name_map[speaker_label] = (
                    f"Unidentified Speaker ({speaker_label})", 0.0
                )

        # Stage 4.2: Post-Clustering Same-Speaker Consolidation
        speaker_name_map = self._consolidate_fragmented_clusters(
            speaker_name_map=speaker_name_map,
            cluster_embeddings=cluster_embeddings,
            cluster_durations=cluster_durations,
        )

        # Stage 4.5: Turn-level disambiguation for clusters that accidentally merged voices
        track_overrides: Dict[int, Tuple[str, float]] = {}
        if directors and len(all_tracks) >= 2:
            track_overrides = await asyncio.to_thread(
                self._refine_mixed_cluster_tracks,
                all_tracks,
                overlapping_intervals,
                waveform,
                sample_rate,
                embedder,
                directors,
                speaker_name_map,
                active_threshold,
            )
            if track_overrides:
                logger.info(
                    f"[Stage 4.5] Refined {len(track_overrides)} individual turns inside merged clusters."
                )

        logger.info(f"Speaker mapping (threshold={active_threshold:.2f}): {speaker_name_map}")

        # -------------------------------------------------------------------
        # Stage 5: Smoothing & Segment Cleanup
        # -------------------------------------------------------------------
        logger.info("[Stage 5] Building and smoothing final segments...")
        raw_segments: List[SpeakerSegment] = []
        for idx, (segment, _track, label) in enumerate(all_tracks):
            duration = segment.end - segment.start
            if duration < MIN_SEGMENT_DURATION_SEC:
                continue  # Drop tiny artifacts

            resolved_name, confidence = track_overrides.get(
                idx,
                speaker_name_map.get(
                    label, (f"Unidentified Speaker ({label})", 0.0)
                ),
            )
            raw_segments.append(SpeakerSegment(
                speaker_id=resolved_name,
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                confidence=round(confidence, 4),
            ))

        # Sort by start time
        raw_segments.sort(key=lambda s: s.start)

        # Merge consecutive same-speaker segments with small gap
        merged_segments = self._merge_consecutive_segments(raw_segments)

        logger.info(
            f"Diarization complete: {len(merged_segments)} final segments "
            f"({len(raw_segments)} before merging)."
        )
        return merged_segments

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _apply_pipeline_hyperparameters(self, pipeline: Any) -> None:
        """
        Safely apply optional Pyannote 3.1 clustering/segmentation hyperparameters
        without breaking mocks or alternative Pyannote versions.
        """
        if pipeline is None:
            return
        params_fn = getattr(pipeline, "parameters", None)
        instantiate_fn = getattr(pipeline, "instantiate", None)
        if callable(params_fn) and callable(instantiate_fn):
            try:
                current = params_fn(instantiated=True)
                if isinstance(current, dict):
                    updated = deepcopy(current)
                    changed = False
                    clustering = updated.get("clustering")
                    if isinstance(clustering, dict):
                        if (
                            settings.DIARIZATION_CLUSTERING_THRESHOLD is not None
                            and "threshold" in clustering
                        ):
                            clustering["threshold"] = float(settings.DIARIZATION_CLUSTERING_THRESHOLD)
                            changed = True
                        if (
                            settings.DIARIZATION_MIN_CLUSTER_SIZE is not None
                            and "min_cluster_size" in clustering
                        ):
                            clustering["min_cluster_size"] = int(settings.DIARIZATION_MIN_CLUSTER_SIZE)
                            changed = True
                    segmentation = updated.get("segmentation")
                    if isinstance(segmentation, dict):
                        if (
                            settings.DIARIZATION_MIN_DURATION_OFF is not None
                            and "min_duration_off" in segmentation
                        ):
                            segmentation["min_duration_off"] = float(settings.DIARIZATION_MIN_DURATION_OFF)
                            changed = True
                    if changed:
                        instantiate_fn(updated)
                        logger.info(
                            "Applied Pyannote pipeline tuning: "
                            f"clustering={updated.get('clustering')}, segmentation={updated.get('segmentation')}"
                        )
                    return
            except Exception as exc:
                logger.debug(f"Pipeline instantiate hyperparameter tuning skipped: {exc}")

        # Graceful attribute fallback when pipeline exposes sub-objects directly
        try:
            clustering_obj = getattr(pipeline, "clustering", None)
            if (
                clustering_obj is not None
                and settings.DIARIZATION_CLUSTERING_THRESHOLD is not None
                and hasattr(clustering_obj, "threshold")
            ):
                clustering_obj.threshold = float(settings.DIARIZATION_CLUSTERING_THRESHOLD)
            segmentation_obj = getattr(pipeline, "segmentation", None)
            if (
                segmentation_obj is not None
                and settings.DIARIZATION_MIN_DURATION_OFF is not None
                and hasattr(segmentation_obj, "min_duration_off")
            ):
                segmentation_obj.min_duration_off = float(settings.DIARIZATION_MIN_DURATION_OFF)
        except Exception as exc:
            logger.debug(f"Direct Pyannote hyperparameter fallback skipped: {exc}")

    @staticmethod
    def _is_identified_label(label: str) -> bool:
        return bool(label and not label.startswith("Unidentified Speaker"))

    def _consolidate_fragmented_clusters(
        self,
        speaker_name_map: Dict[str, Tuple[str, float]],
        cluster_embeddings: Dict[str, List[float]],
        cluster_durations: Dict[str, float],
        merge_similarity_threshold: Optional[float] = None,
    ) -> Dict[str, Tuple[str, float]]:
        """
        Stage 4.2 — Consolidate fragmented acoustic clusters belonging to one human speaker:
        (a) Clusters resolving to the same enrolled director are unified.
        (b) High-similarity unidentified/mixed clusters (centroid cosine >= threshold, default 0.70)
            merge into the dominant/identified speaker label without merging distinct directors.
        """
        threshold = (
            float(merge_similarity_threshold)
            if merge_similarity_threshold is not None
            else float(settings.CLUSTER_MERGE_SIMILARITY_THRESHOLD)
        )
        labels = list(speaker_name_map.keys())
        if len(labels) < 2:
            return dict(speaker_name_map)

        parent: Dict[str, str] = {lbl: lbl for lbl in labels}
        comp_director: Dict[str, Optional[str]] = {
            lbl: (
                speaker_name_map[lbl][0]
                if self._is_identified_label(speaker_name_map[lbl][0])
                else None
            )
            for lbl in labels
        }
        comp_best_score: Dict[str, float] = {
            lbl: speaker_name_map[lbl][1] for lbl in labels
        }

        def _find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _pick_root(root_a: str, root_b: str) -> Tuple[str, str]:
            dir_a, dir_b = comp_director[root_a], comp_director[root_b]
            if dir_a and not dir_b:
                return root_a, root_b
            if dir_b and not dir_a:
                return root_b, root_a
            dur_a = cluster_durations.get(root_a, 0.0)
            dur_b = cluster_durations.get(root_b, 0.0)
            if abs(dur_a - dur_b) > 1e-6:
                return (root_a, root_b) if dur_a > dur_b else (root_b, root_a)
            if abs(comp_best_score[root_a] - comp_best_score[root_b]) > 1e-6:
                return (root_a, root_b) if comp_best_score[root_a] >= comp_best_score[root_b] else (root_b, root_a)
            return (root_a, root_b) if root_a <= root_b else (root_b, root_a)

        # Pass A: Unify clusters that resolved to the exact same enrolled director
        for i, lbl_a in enumerate(labels):
            for lbl_b in labels[i + 1 :]:
                ra, rb = _find(lbl_a), _find(lbl_b)
                if ra == rb:
                    continue
                if comp_director[ra] and comp_director[ra] == comp_director[rb]:
                    win, lose = _pick_root(ra, rb)
                    parent[lose] = win
                    comp_best_score[win] = max(comp_best_score[win], comp_best_score[lose])

        # Pass B: Merge high-similarity unidentified / cross clusters (never merging distinct enrolled directors)
        candidate_pairs: List[Tuple[float, str, str]] = []
        for i, lbl_a in enumerate(labels):
            emb_a = cluster_embeddings.get(lbl_a)
            if not emb_a:
                continue
            for lbl_b in labels[i + 1 :]:
                emb_b = cluster_embeddings.get(lbl_b)
                if not emb_b:
                    continue
                sim = compute_cosine_similarity(emb_a, emb_b)
                if sim >= threshold:
                    candidate_pairs.append((sim, lbl_a, lbl_b))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        for sim, lbl_a, lbl_b in candidate_pairs:
            ra, rb = _find(lbl_a), _find(lbl_b)
            if ra == rb:
                continue
            dir_a, dir_b = comp_director[ra], comp_director[rb]
            if dir_a and dir_b and dir_a != dir_b:
                continue  # Never collapse two distinct enrolled directors

            win, lose = _pick_root(ra, rb)
            parent[lose] = win
            comp_director[win] = dir_a or dir_b
            comp_best_score[win] = max(comp_best_score[win], comp_best_score[lose] if comp_director[lose] else sim)
            logger.info(
                f"[Stage 4.2] Consolidated cluster '{lose}' into '{win}' "
                f"(resolved='{comp_director[win] or f'Unidentified Speaker ({win})'}', sim={sim:.3f})."
            )

        consolidated: Dict[str, Tuple[str, float]] = {}
        for lbl in labels:
            root = _find(lbl)
            target_dir = comp_director[root]
            if target_dir:
                target_label = target_dir
                target_score = speaker_name_map[lbl][1] if comp_director[lbl] == target_dir else comp_best_score[root]
            else:
                target_label = f"Unidentified Speaker ({root})"
                target_score = comp_best_score[root] if root == lbl else max(speaker_name_map[lbl][1], comp_best_score[root])
            consolidated[lbl] = (target_label, target_score)

        return consolidated

    def _run_pipeline_inference(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> Any:
        """Run pyannote pipeline in a synchronous context (called via to_thread)."""
        audio_input = {"waveform": waveform, "sample_rate": sample_rate}
        pipeline_kwargs: Dict[str, int] = {}
        if num_speakers is not None:
            pipeline_kwargs["num_speakers"] = int(num_speakers)
        if min_speakers is not None:
            pipeline_kwargs["min_speakers"] = int(min_speakers)
        if max_speakers is not None:
            pipeline_kwargs["max_speakers"] = int(max_speakers)

        result = (
            self._pipeline(audio_input, **pipeline_kwargs)
            if pipeline_kwargs
            else self._pipeline(audio_input)
        )

        # Pyannote 4.x may return DiarizeOutput or Annotation
        if hasattr(result, "speaker_diarization"):
            return result.speaker_diarization
        return result

    def _find_overlapping_intervals(self, annotation: Any) -> List[Tuple[float, float]]:
        """
        Find time intervals where more than one speaker is active (cross-talk).
        Returns sorted list of (start, end) overlap intervals.
        """
        overlaps: List[Tuple[float, float]] = []
        try:
            # pyannote Annotation.get_overlap() returns a Timeline of overlapping regions
            overlap_timeline = annotation.get_overlap()
            for segment in overlap_timeline:
                overlaps.append((segment.start, segment.end))
        except Exception:
            # Fallback: manual overlap detection from tracks
            tracks = list(annotation.itertracks(yield_label=True))
            for i, (seg_a, _, label_a) in enumerate(tracks):
                for j, (seg_b, _, label_b) in enumerate(tracks):
                    if j <= i or label_a == label_b:
                        continue
                    overlap_start = max(seg_a.start, seg_b.start)
                    overlap_end = min(seg_a.end, seg_b.end)
                    if overlap_end > overlap_start:
                        overlaps.append((overlap_start, overlap_end))

        # Merge overlapping overlap-intervals themselves
        if not overlaps:
            return []
        overlaps.sort()
        merged = [overlaps[0]]
        for start, end in overlaps[1:]:
            if start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _overlap_ratio(start: float, end: float, overlaps: List[Tuple[float, float]]) -> float:
        """Compute fraction of [start, end] that overlaps with any concurrent speaker interval."""
        duration = end - start
        if duration <= 0.0:
            return 1.0
        total_overlap = 0.0
        for ov_start, ov_end in overlaps:
            ov = min(end, ov_end) - max(start, ov_start)
            if ov > 0.0:
                total_overlap += ov
        return min(1.0, total_overlap / duration)

    @staticmethod
    def _subtract_overlaps(
        start: float,
        end: float,
        overlaps: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Subtract sorted overlap intervals from [start, end], returning non-overlapping spans."""
        spans: List[Tuple[float, float]] = [(start, end)]
        for ov_start, ov_end in overlaps:
            if ov_end <= start:
                continue
            if ov_start >= end:
                break
            next_spans: List[Tuple[float, float]] = []
            for sp_s, sp_e in spans:
                if ov_end <= sp_s or ov_start >= sp_e:
                    next_spans.append((sp_s, sp_e))
                else:
                    if ov_start > sp_s:
                        next_spans.append((sp_s, ov_start))
                    if ov_end < sp_e:
                        next_spans.append((ov_end, sp_e))
            spans = next_spans
        return spans

    def _is_in_overlap(
        self, start: float, end: float, overlaps: List[Tuple[float, float]]
    ) -> bool:
        """Check if a segment substantially overlaps with any overlap interval."""
        for ov_start, ov_end in overlaps:
            overlap_amount = max(0.0, min(end, ov_end) - max(start, ov_start))
            segment_duration = end - start
            if segment_duration > 0 and (overlap_amount / segment_duration) > 0.5:
                return True
        return False

    def _extract_cluster_embedding(
        self, embedder: Any, clean_slices: List[Dict[str, Any]]
    ) -> List[float]:
        """Synchronously extract duration-weighted centroid embeddings, skipping NaN/too-short fragments."""
        from boardmeet_stt.diarization.enrollment import l2_normalize

        weighted_vecs: List[np.ndarray] = []
        last_error: Optional[Exception] = None
        for audio_slice in clean_slices:
            try:
                vec = embedder.extract_from_tensor(audio_slice)
            except (ValueError, RuntimeError) as exc:
                last_error = exc
                logger.debug(
                    f"Skipping brief/non-finite slice ({audio_slice['waveform'].shape[-1]} samples): {exc}"
                )
                continue
            samples = int(audio_slice["waveform"].shape[-1])
            weighted_vecs.append(np.asarray(vec, dtype=np.float64) * float(max(1, samples)))

        if not weighted_vecs:
            if len(clean_slices) > 1:
                combined_wf = (
                    torch.cat([s["waveform"] for s in clean_slices], dim=-1)
                    if torch is not None
                    else np.concatenate([np.asarray(s["waveform"]) for s in clean_slices], axis=-1)
                )
                return embedder.extract_from_tensor(
                    {"waveform": combined_wf, "sample_rate": clean_slices[0]["sample_rate"]}
                )
            if last_error is not None:
                raise last_error
            raise ValueError("No slices available for cluster embedding extraction.")
        if len(weighted_vecs) == 1:
            return l2_normalize(weighted_vecs[0].tolist())
        return l2_normalize(np.sum(weighted_vecs, axis=0).tolist())

    def _refine_mixed_cluster_tracks(
        self,
        all_tracks: list,
        overlapping_intervals: List[Tuple[float, float]],
        waveform: torch.Tensor,
        sample_rate: int,
        embedder: Any,
        directors: List[Dict[str, Any]],
        speaker_name_map: Dict[str, Tuple[str, float]],
        active_threshold: float,
    ) -> Dict[int, Tuple[str, float]]:
        """
        Resolve individual solo turns (>= MIN_TURN_REFINE_SEC = 0.60s) inside multi-turn clusters
        when acoustic clustering accidentally merged multiple speakers under one label.
        """
        resolved_track_counts: Dict[str, int] = {}
        for _seg, _track, lbl in all_tracks:
            resolved_key = speaker_name_map.get(lbl, (lbl, 0.0))[0]
            resolved_track_counts[resolved_key] = resolved_track_counts.get(resolved_key, 0) + 1

        min_refine_sec = float(getattr(settings, "MIN_TURN_REFINE_SEC", MIN_TURN_REFINE_SEC))
        overrides: Dict[int, Tuple[str, float]] = {}
        for idx, (segment, _track, label) in enumerate(all_tracks):
            resolved_key = speaker_name_map.get(label, (label, 0.0))[0]
            if resolved_track_counts.get(resolved_key, 0) < 2:
                continue

            clean_spans = self._subtract_overlaps(segment.start, segment.end, overlapping_intervals)
            longest_clean = max(clean_spans, key=lambda s: s[1] - s[0], default=None)
            if not longest_clean or (longest_clean[1] - longest_clean[0]) < min_refine_sec:
                continue

            start_sample = int(longest_clean[0] * sample_rate)
            end_sample = min(int(longest_clean[1] * sample_rate), waveform.shape[-1])
            if end_sample - start_sample < int(min_refine_sec * sample_rate * 0.9):
                continue

            turn_waveform = waveform[:, start_sample:end_sample]
            turn_rms = (
                float(torch.sqrt(torch.mean(turn_waveform.float() ** 2)).item())
                if torch is not None and isinstance(turn_waveform, torch.Tensor)
                else float(np.sqrt(np.mean(np.asarray(turn_waveform, dtype=np.float64) ** 2)))
            )
            if turn_rms < MIN_TURN_REFINE_RMS:
                continue

            try:
                turn_emb = embedder.extract_from_tensor(
                    {"waveform": turn_waveform, "sample_rate": sample_rate}
                )
            except Exception:
                continue

            match = match_speaker_detailed(turn_emb, directors, threshold=active_threshold)
            if not match.is_identified:
                continue

            cluster_label, _cluster_score = speaker_name_map.get(
                label, (f"Unidentified Speaker ({label})", 0.0)
            )
            if cluster_label.startswith("Unidentified Speaker"):
                if not match.is_ambiguous:
                    overrides[idx] = (match.matched_label, match.score)
                continue

            if match.matched_label != cluster_label and not match.is_ambiguous:
                cluster_turn_score = max(
                    (
                        compute_cosine_similarity(turn_emb, d["voice_embedding"])
                        for d in directors
                        if isinstance(d.get("voice_embedding"), list)
                        and len(d["voice_embedding"]) > 0
                        and (
                            f"{d.get('name', '')} ({d.get('designation', '')})".strip() == cluster_label
                            or str(d.get("name", "")).strip() == cluster_label
                        )
                    ),
                    default=0.0,
                )
                if match.score >= cluster_turn_score + TURN_OVERRIDE_MARGIN:
                    overrides[idx] = (match.matched_label, match.score)

        return overrides

    def _collect_clean_turns(
        self,
        all_tracks: list,
        overlapping_intervals: List[Tuple[float, float]],
        waveform: torch.Tensor,
        sample_rate: int,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Collect clean solo turns per speaker cluster.
        - Pass 1: non-overlapping turns >= MIN_TURN_DURATION_SEC (0.80s).
        - Pass 2: non-overlapping short turns >= MIN_SEGMENT_DURATION_SEC (0.25s).
        - Pass 3: trimmed non-overlapping sub-spans (or lowest-overlap slices >= 0.25s)
          for clusters whose every segment partially overlapped another speaker.
        """
        speaker_turns: Dict[str, List[Dict[str, Any]]] = {}
        speaker_pooled_sec: Dict[str, float] = {}
        all_labels = {label for _seg, _track, label in all_tracks}

        def _append_slice(label: str, span_start: float, span_end: float) -> None:
            duration = span_end - span_start
            if duration <= 0.0:
                return
            pooled = speaker_pooled_sec.get(label, 0.0)
            if pooled >= MAX_POOL_DURATION_SEC:
                return
            start_sample = int(span_start * sample_rate)
            end_sample = min(int(span_end * sample_rate), waveform.shape[-1])
            if end_sample <= start_sample:
                return
            audio_dict = {
                "waveform": waveform[:, start_sample:end_sample],
                "sample_rate": sample_rate,
            }
            speaker_turns.setdefault(label, []).append(audio_dict)
            speaker_pooled_sec[label] = pooled + duration

        def _append_turns(min_duration_sec: float, target_labels: set) -> None:
            for segment, _track, label in all_tracks:
                if label not in target_labels:
                    continue
                duration = segment.end - segment.start
                if duration < min_duration_sec:
                    continue
                if self._is_in_overlap(segment.start, segment.end, overlapping_intervals):
                    continue
                _append_slice(label, segment.start, segment.end)

        # Pass 1: high-confidence longer turns (>= 0.80s)
        _append_turns(MIN_TURN_DURATION_SEC, all_labels)

        # Pass 2 fallback: clusters with only short non-overlapping replies (>= 0.25s)
        missing_labels = {lbl for lbl in all_labels if not speaker_turns.get(lbl)}
        if missing_labels:
            _append_turns(MIN_SEGMENT_DURATION_SEC, missing_labels)

        # Pass 3 fallback: trim overlap portions cleanly or use least-overlapped slice
        still_missing = {lbl for lbl in all_labels if not speaker_turns.get(lbl)}
        for lbl in still_missing:
            candidates = []
            for segment, _track, seg_lbl in all_tracks:
                if seg_lbl != lbl:
                    continue
                for clean_s, clean_e in self._subtract_overlaps(segment.start, segment.end, overlapping_intervals):
                    if (clean_e - clean_s) >= MIN_SEGMENT_DURATION_SEC:
                        _append_slice(lbl, clean_s, clean_e)
                if (segment.end - segment.start) >= MIN_SEGMENT_DURATION_SEC:
                    ratio = self._overlap_ratio(segment.start, segment.end, overlapping_intervals)
                    candidates.append((ratio, -(segment.end - segment.start), segment.start, segment.end))

            if not speaker_turns.get(lbl) and candidates:
                candidates.sort()
                for _ratio, _neg_dur, seg_s, seg_e in candidates:
                    _append_slice(lbl, seg_s, seg_e)
                    if speaker_pooled_sec.get(lbl, 0.0) >= MAX_POOL_DURATION_SEC:
                        break

        return speaker_turns

    def _merge_consecutive_segments(
        self, segments: List[SpeakerSegment]
    ) -> List[SpeakerSegment]:
        """
        Merge consecutive same-speaker segments with gap < MERGE_GAP_THRESHOLD_SEC.
        """
        if not segments:
            return []

        merge_gap_sec = float(getattr(settings, "MERGE_GAP_THRESHOLD_SEC", MERGE_GAP_THRESHOLD_SEC))
        merged: List[SpeakerSegment] = [segments[0].model_copy()]
        for seg in segments[1:]:
            prev = merged[-1]
            gap = seg.start - prev.end
            if seg.speaker_id == prev.speaker_id and gap < merge_gap_sec:
                # Extend previous segment safely without shrinking if nested overlap occurs
                merged[-1] = SpeakerSegment(
                    speaker_id=prev.speaker_id,
                    start=prev.start,
                    end=max(prev.end, seg.end),
                    confidence=max(prev.confidence or 0.0, seg.confidence or 0.0),
                    text=None,
                )
            else:
                merged.append(seg.model_copy())

        return merged

    async def _load_directors_from_db(self, org_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load active directors with voice embeddings from MongoDB (tenant-scoped when applicable)."""
        db = db_manager.get_async_db()
        if db is None:
            logger.warning("MongoDB not connected. Cannot load directors for matching.")
            return []

        query: Dict[str, Any] = {
            "is_active": True,
            "voice_embedding": {"$ne": None},
        }
        if settings.REQUIRE_SERVICE_AUTH or (org_id is not None and org_id != settings.DEFAULT_ORG_ID):
            query["org_id"] = org_id or settings.DEFAULT_ORG_ID

        directors: List[Dict[str, Any]] = []
        try:
            cursor = db["directors"].find(query)
            async for doc in cursor:
                directors.append(doc)
            logger.info(f"Loaded {len(directors)} enrolled directors from DB.")
        except Exception as exc:
            logger.error(f"Failed to load directors: {exc}", exc_info=True)

        return directors

    async def process_next_pending_meeting(self) -> Optional[str]:
        """
        Atomically claim one pending meeting (`status == 'processing'` without an active
        `diarization_locked_at` lock) using Motor `find_one_and_update`, run diarization
        + word-speaker alignment, and persist results.
        """
        db = db_manager.get_async_db()
        if db is None:
            return None

        now = datetime.now(timezone.utc)
        job = await db["meetings"].find_one_and_update(
            {
                "status": MeetingStatus.PROCESSING.value,
                "audio_path": {"$ne": None},
                "diarization_locked_at": {"$exists": False},
            },
            {
                "$set": {
                    "diarization_locked_at": now,
                    "diarization_worker_pid": os.getpid(),
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        if not job:
            return None

        meeting_id = str(job["_id"])
        audio_path = job.get("audio_path")
        logger.info(f"[Standalone Worker] Claimed meeting '{meeting_id}' for diarization.")

        try:
            if not audio_path or not Path(audio_path).is_file():
                raise FileNotFoundError(f"Audio file for meeting '{meeting_id}' not found: '{audio_path}'")

            job_org_id = job.get("org_id")
            if job_org_id is not None or settings.REQUIRE_SERVICE_AUTH:
                speaker_segments = await self.diarize_audio(
                    audio_file_path=audio_path,
                    org_id=job_org_id,
                )
            else:
                speaker_segments = await self.diarize_audio(audio_file_path=audio_path)
            if not speaker_segments and getattr(self, "_last_init_error", None):
                raise RuntimeError(f"Diarization model unavailable: {self._last_init_error}")

            raw_words = [
                WordTimestamp(**w) if isinstance(w, dict) else w
                for w in job.get("raw_words", [])
            ]
            diarized_transcript = merge_words_and_speakers(raw_words, speaker_segments)

            await db["meetings"].find_one_and_update(
                {"_id": job["_id"]},
                {
                    "$set": {
                        "speaker_segments": [seg.model_dump() for seg in speaker_segments],
                        "raw_words": [w.model_dump() for w in raw_words],
                        "diarized_transcript": [b.model_dump() for b in diarized_transcript],
                        "status": MeetingStatus.COMPLETED.value,
                        "diarized_at": datetime.now(timezone.utc),
                    },
                    "$unset": {"diarization_locked_at": "", "diarization_worker_pid": ""},
                },
            )
            logger.info(
                f"[Standalone Worker] Completed meeting '{meeting_id}': "
                f"{len(speaker_segments)} segments, {len(diarized_transcript)} blocks."
            )
            return meeting_id
        except Exception as exc:
            logger.error(f"[Standalone Worker] Failed meeting '{meeting_id}': {exc}", exc_info=True)
            await db["meetings"].find_one_and_update(
                {"_id": job["_id"]},
                {
                    "$set": {"status": MeetingStatus.FAILED.value, "diarization_error": str(exc)},
                    "$unset": {"diarization_locked_at": "", "diarization_worker_pid": ""},
                },
            )
            return None

    async def run_loop(
        self,
        poll_interval_sec: float = 2.0,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Standalone async Motor worker loop that polls and processes queued meetings."""
        await db_manager.connect()
        self.initialize_pipeline()
        logger.info("Diarization Worker async polling loop started.")
        try:
            while stop_event is None or not stop_event.is_set():
                processed_id = await self.process_next_pending_meeting()
                if processed_id is None:
                    await asyncio.sleep(poll_interval_sec)
        finally:
            await db_manager.close()


_WORKER_SINGLETON: Optional[DiarizationWorker] = None
_WORKER_LOCK = threading.Lock()


def get_diarization_worker() -> DiarizationWorker:
    """Return a warm singleton DiarizationWorker so Pyannote weights load once per process."""
    global _WORKER_SINGLETON
    if _WORKER_SINGLETON is not None:
        return _WORKER_SINGLETON
    with _WORKER_LOCK:
        if _WORKER_SINGLETON is None:
            _WORKER_SINGLETON = DiarizationWorker()
        return _WORKER_SINGLETON


def run_worker():
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Diarization Worker Service...")
    worker = get_diarization_worker()
    asyncio.run(worker.run_loop())


if __name__ == "__main__":
    run_worker()
