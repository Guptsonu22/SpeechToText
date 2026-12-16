import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from boardmeet_stt.schemas.schemas import GlossaryCategory, MoMBlock

logger = logging.getLogger("mom_engine.glossary")

MAX_GLOSSARY_RULES = 500
MAX_PHRASE_LENGTH = 120

DEFAULT_BANKING_GLOSSARY: List[Dict[str, str]] = [
    {"wrong_phrase": "ebita", "correct_term": "EBITDA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "e bit da", "correct_term": "EBITDA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "ebitda", "correct_term": "EBITDA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "kasa", "correct_term": "CASA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "casa", "correct_term": "CASA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "kaasa", "correct_term": "CASA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "capex", "correct_term": "CAPEX", "category": GlossaryCategory.CORPORATE.value},
    {"wrong_phrase": "cap ex", "correct_term": "CAPEX", "category": GlossaryCategory.CORPORATE.value},
    {"wrong_phrase": "npa", "correct_term": "NPA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "non performing asset", "correct_term": "NPA", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "crar", "correct_term": "CRAR", "category": GlossaryCategory.BANKING.value},
    {"wrong_phrase": "c rar", "correct_term": "CRAR", "category": GlossaryCategory.BANKING.value},
]


def normalize_phrase(phrase: str) -> str:
    """Collapse surrounding and repeated internal whitespace to single spaces."""
    return " ".join((phrase or "").strip().split())


_normalize_phrase = normalize_phrase


class GlossaryCorrector:
    """
    Corrects mistranscribed banking & corporate acronyms and phonetic variations
    using longest-phrase-first single-pass matching safe for Unicode/Devanagari context.
    """

    def __init__(self, glossary_items: Optional[List[Dict[str, Any]]] = None):
        self.rules: Dict[str, str] = {}
        self._compiled_pattern: Optional[re.Pattern] = None

        if glossary_items:
            for item in glossary_items:
                wrong = _normalize_phrase(str(item.get("wrong_phrase", ""))).lower()
                correct = str(item.get("correct_term", "")).strip()
                if not wrong or not correct:
                    continue
                if len(wrong) > MAX_PHRASE_LENGTH or len(correct) > MAX_PHRASE_LENGTH:
                    logger.warning(f"Skipping oversized glossary rule (>{MAX_PHRASE_LENGTH} chars): '{wrong[:32]}...'")
                    continue
                if len(self.rules) >= MAX_GLOSSARY_RULES and wrong not in self.rules:
                    logger.warning(f"Glossary rule cap ({MAX_GLOSSARY_RULES}) reached; ignoring extra rules.")
                    break
                self.rules[wrong] = correct

        self._rebuild_pattern()

    def _rebuild_pattern(self) -> None:
        """Compile a single-pass alternation regex ordered longest-phrase-first."""
        if not self.rules:
            self._compiled_pattern = None
            return

        sorted_phrases = sorted(self.rules.keys(), key=lambda p: (-len(p), p))
        sub_patterns: List[str] = []
        for phrase in sorted_phrases:
            tokens = phrase.split(" ")
            escaped_phrase = r"\s+".join(re.escape(tok) for tok in tokens)
            sub_patterns.append(escaped_phrase)

        # Avoid matching inside larger English words or Devanagari word chars (excluding punctuation ।, ॥, ॰)
        word_chars = r"\w\u0900-\u0963\u0966-\u096F\u0971-\u097F"
        boundary_prefix = f"(?<![{word_chars}])"
        boundary_suffix = f"(?![{word_chars}])"
        combined = f"{boundary_prefix}({'|'.join(sub_patterns)}){boundary_suffix}"
        self._compiled_pattern = re.compile(combined, re.IGNORECASE)

    def correct_text_with_stats(self, text: str) -> Tuple[str, int, Dict[str, int]]:
        """
        Replace glossary occurrences in a single pass and return:
        (corrected_text, total_replacements, per_term_counts).
        """
        if not text or self._compiled_pattern is None:
            return text, 0, {}

        replacements = 0
        matched_terms: Dict[str, int] = {}

        def _replace_match(match: re.Match) -> str:
            nonlocal replacements
            original_span = match.group(0)
            matched_key = normalize_phrase(match.group(1)).lower()
            target = self.rules.get(matched_key, original_span)
            if original_span == target:
                return original_span
            replacements += 1
            matched_terms[target] = matched_terms.get(target, 0) + 1
            return target

        corrected = self._compiled_pattern.sub(_replace_match, text)
        return corrected, replacements, matched_terms

    def correct_text_detailed(self, text: str) -> Tuple[str, int]:
        """Replace occurrences and return (corrected_text, replacement_count)."""
        corrected, count, _ = self.correct_text_with_stats(text)
        return corrected, count

    def correct_text(self, text: str) -> str:
        """Replace occurrences of wrong phrases with standardized terms using case-insensitive matching."""
        corrected, _, _ = self.correct_text_with_stats(text)
        return corrected

    def correct_blocks(self, blocks: List[MoMBlock]) -> Tuple[List[MoMBlock], Dict[str, Any]]:
        """
        Return glossary-standardized copies of MoMBlocks (non-mutating on inputs)
        along with replacement summary statistics.
        """
        corrected_blocks: List[MoMBlock] = []
        total_replacements = 0
        blocks_modified = 0
        term_counts: Dict[str, int] = {}

        for block in blocks:
            updated_block = block.model_copy(deep=True)
            new_text, count, block_terms = self.correct_text_with_stats(updated_block.text)
            updated_block.text = new_text

            if count > 0:
                blocks_modified += 1
                total_replacements += count
                for term, cnt in block_terms.items():
                    term_counts[term] = term_counts.get(term, 0) + cnt

            if updated_block.words:
                # Standardize single-word tokens where applicable while preserving timestamps
                for word_obj in updated_block.words:
                    word_obj.word = self.correct_text(word_obj.word)

            corrected_blocks.append(updated_block)

        stats: Dict[str, Any] = {
            "total_replacements": total_replacements,
            "blocks_modified": blocks_modified,
            "total_blocks": len(corrected_blocks),
            "matched_terms": term_counts,
            "rules_count": len(self.rules),
        }
        return corrected_blocks, stats


async def load_glossary_corrector(
    db: Any,
    include_defaults: bool = True,
    org_id: Optional[str] = None,
) -> GlossaryCorrector:
    """
    Build a GlossaryCorrector combining optional built-in banking defaults with
    live rules stored in MongoDB `glossary` (tenant-scoped when applicable; DB rules override defaults).
    """
    merged: Dict[str, Dict[str, Any]] = {}
    if include_defaults:
        for item in DEFAULT_BANKING_GLOSSARY:
            key = _normalize_phrase(item["wrong_phrase"]).lower()
            merged[key] = dict(item)

    if db is not None:
        from boardmeet_stt.core.config import settings

        query: Dict[str, Any] = {}
        if settings.REQUIRE_SERVICE_AUTH or (org_id is not None and org_id != settings.DEFAULT_ORG_ID):
            query["org_id"] = org_id or settings.DEFAULT_ORG_ID

        cursor = db["glossary"].find(query)
        async for doc in cursor:
            wrong = _normalize_phrase(str(doc.get("wrong_phrase", ""))).lower()
            correct = str(doc.get("correct_term", "")).strip()
            if wrong and correct:
                merged[wrong] = {
                    "wrong_phrase": wrong,
                    "correct_term": correct,
                    "category": doc.get("category", GlossaryCategory.BANKING.value),
                }

    return GlossaryCorrector(list(merged.values()))
