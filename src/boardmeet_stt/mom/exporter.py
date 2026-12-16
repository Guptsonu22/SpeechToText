from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
import unicodedata
import uuid

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from boardmeet_stt.mom.merger import compute_speaker_summary
from boardmeet_stt.schemas.schemas import MoMBlock

logger = logging.getLogger("mom_engine.exporter")

_NAVY = RGBColor(15, 42, 77)
_SLATE = RGBColor(71, 85, 105)
_DARK = RGBColor(30, 41, 59)
_XML_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_LATIN_REPLACEMENTS = {
    "\u2014": "--",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "*",
    "\u2026": "...",
    "\u0964": ".",
    "\u0965": ".",
}

_FONT_CANDIDATES: List[Tuple[str, Optional[str]]] = [
    # Windows Unicode (Latin + Devanagari single file) and Latin-first fallbacks
    (r"C:\Windows\Fonts\Nirmala.ttc", r"C:\Windows\Fonts\Nirmala.ttc"),
    (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
    # Linux (Debian/Ubuntu Docker) — Latin-capable primary font FIRST (NotoSansDevanagari lacks A-Z/a-z)
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"),
    # macOS
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
]

_FALLBACK_SCRIPT_FONT_CANDIDATES: List[Tuple[str, Optional[str]]] = [
    # Devanagari & Indic script fallbacks paired with primary Latin fonts via fpdf2 set_fallback_fonts
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"),
    (r"C:\Windows\Fonts\Nirmala.ttc", r"C:\Windows\Fonts\Nirmala.ttc"),
    (r"C:\Windows\Fonts\mangal.ttf", r"C:\Windows\Fonts\mangal.ttf"),
]


def _atomic_write_file(target_path: Union[str, Path], writer: Callable[[Path], None]) -> Path:
    """Write output to a unique temporary sibling file first, then atomically replace target_path."""
    final_path = Path(target_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(f".{final_path.stem}.{uuid.uuid4().hex[:8]}.tmp{final_path.suffix}")
    try:
        writer(tmp_path)
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return final_path


def _xml_safe_text(text: Any) -> str:
    """Strip XML-illegal ASCII control bytes so python-docx never raises ValueError."""
    return _XML_CONTROL_CHARS_RE.sub("", str(text or ""))


def _find_unicode_fonts(
    custom_font_path: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Locate a Unicode/Devanagari TrueType font pair (regular, bold) for fpdf2."""
    if custom_font_path is not None:
        candidate = Path(custom_font_path)
        if candidate.is_file():
            return str(candidate), str(candidate)

    for reg_str, bold_str in _FONT_CANDIDATES:
        reg_path = Path(reg_str)
        if reg_path.is_file():
            bold_path = Path(bold_str) if bold_str else reg_path
            return str(reg_path), str(bold_path if bold_path.is_file() else reg_path)
    return None, None


def _find_fallback_unicode_fonts(exclude_reg_path: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Locate secondary script font (e.g. NotoSansDevanagari alongside NotoSans) for mixed-language PDFs."""
    excluded = str(Path(exclude_reg_path).resolve()) if exclude_reg_path else None
    for reg_str, bold_str in _FALLBACK_SCRIPT_FONT_CANDIDATES:
        reg_path = Path(reg_str)
        if not reg_path.is_file():
            continue
        if excluded and str(reg_path.resolve()) == excluded:
            continue
        bold_path = Path(bold_str) if bold_str else reg_path
        return str(reg_path), str(bold_path if bold_path.is_file() else reg_path)
    return None, None


def _sanitize_for_latin(text: str) -> str:
    """Safely transliterate/replace non-Latin characters when core PDF fonts are active."""
    cleaned = text or ""
    for src, dst in _LATIN_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    normalized = unicodedata.normalize("NFKD", cleaned)
    return normalized.encode("latin-1", errors="replace").decode("latin-1")


def _format_duration_label(duration_sec: float) -> str:
    """Format talk-time seconds into readable label."""
    sec = max(0.0, float(duration_sec))
    if sec < 60.0:
        return f"{sec:.1f}s"
    mins = int(sec // 60)
    rem_sec = sec % 60.0
    return f"{mins}m {rem_sec:04.1f}s"


def _derive_duration_str(blocks: List[MoMBlock], duration_str: Optional[str]) -> str:
    if duration_str and duration_str.strip():
        return duration_str.strip()
    if blocks:
        return f"{blocks[0].start_time} - {blocks[-1].end_time}"
    return "00:00 - 00:00"


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table: Table, color: str = "CBD5E1") -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tbl_pr.append(borders)


def _add_bottom_border(paragraph: Paragraph, color: str = "0F2A4D") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    pbdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="12" w:space="4" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    p_pr.append(pbdr)


def _format_cell_text(cell: Any, text: str, *, bold: bool = False, color: RGBColor = _DARK, size_pt: int = 10) -> None:
    cell.text = ""
    para = cell.paragraphs[0]
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(2)
    run = para.add_run(_xml_safe_text(text))
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color


def _build_metadata_rows(
    meeting_id: str,
    date_str: str,
    blocks: List[MoMBlock],
    attendees: List[Dict[str, Any]],
    *,
    meeting_status: str,
    duration_str: Optional[str],
    stt_provider: Optional[str],
    glossary_stats: Optional[Dict[str, Any]],
) -> List[Tuple[str, str]]:
    unique_speakers = len(attendees) if attendees else len({b.speaker_name for b in blocks})
    rows: List[Tuple[str, str]] = [
        ("Meeting ID", meeting_id),
        ("Date & Time", date_str),
        ("Status", (meeting_status or "completed").upper()),
        ("Duration", _derive_duration_str(blocks, duration_str)),
        ("Total Speakers", str(unique_speakers)),
        ("Transcript Blocks", str(len(blocks))),
    ]
    if stt_provider:
        rows.append(("STT Engine", str(stt_provider)))
    if glossary_stats and isinstance(glossary_stats, dict):
        repl_count = glossary_stats.get("total_replacements", 0)
        rows.append(("Glossary Standardized", f"{repl_count} term replacements applied"))
    return rows


def export_mom_docx(
    meeting_id: str,
    title: str,
    date_str: str,
    blocks: List[MoMBlock],
    output_path: Union[str, Path],
    *,
    attendees_summary: Optional[List[Dict[str, Any]]] = None,
    glossary_stats: Optional[Dict[str, Any]] = None,
    stt_provider: Optional[str] = None,
    duration_str: Optional[str] = None,
    meeting_status: str = "completed",
) -> Path:
    """Generate corporate-formatted Word (.docx) Minutes of Meeting document atomically."""
    attendees = (
        list(attendees_summary)
        if attendees_summary is not None
        else compute_speaker_summary(blocks)
    )

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
        footer_para = section.footer.paragraphs[0]
        footer_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        footer_run = footer_para.add_run(
            _xml_safe_text(
                f"Confidential -- BoardMeet 360 Archival Minutes | Meeting ID: {meeting_id} | Generated: {generated_utc}"
            )
        )
        footer_run.font.name = "Calibri"
        footer_run.font.size = Pt(8)
        footer_run.font.color.rgb = _SLATE

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = _DARK

    # Corporate Banner Header
    banner_p = doc.add_paragraph()
    banner_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    banner_p.paragraph_format.space_before = Pt(0)
    banner_p.paragraph_format.space_after = Pt(2)
    banner_run = banner_p.add_run("MINUTES OF THE BOARD MEETING")
    banner_run.bold = True
    banner_run.font.name = "Calibri"
    banner_run.font.size = Pt(16)
    banner_run.font.color.rgb = _NAVY

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(8)
    title_run = title_p.add_run(_xml_safe_text(title or f"Board Meeting ({meeting_id})"))
    title_run.bold = True
    title_run.font.name = "Calibri"
    title_run.font.size = Pt(13)
    title_run.font.color.rgb = _SLATE
    _add_bottom_border(title_p)

    # Metadata Summary Table
    meta_rows = _build_metadata_rows(
        meeting_id,
        date_str,
        blocks,
        attendees,
        meeting_status=meeting_status,
        duration_str=duration_str,
        stt_provider=stt_provider,
        glossary_stats=glossary_stats,
    )
    meta_table = doc.add_table(rows=len(meta_rows), cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(meta_table)
    for row_idx, (label, val) in enumerate(meta_rows):
        row_cells = meta_table.rows[row_idx].cells
        _set_cell_margins(row_cells[0])
        _set_cell_margins(row_cells[1])
        _set_cell_shading(row_cells[0], "F1F5F9")
        _format_cell_text(row_cells[0], label, bold=True, color=_NAVY, size_pt=9.5)
        _format_cell_text(row_cells[1], val, bold=False, color=_DARK, size_pt=9.5)

    # Section 1: Attendees & Participation Summary
    att_heading = doc.add_paragraph()
    att_heading.paragraph_format.space_before = Pt(14)
    att_heading.paragraph_format.space_after = Pt(6)
    att_run = att_heading.add_run("ATTENDEES & PARTICIPATION SUMMARY")
    att_run.bold = True
    att_run.font.size = Pt(11.5)
    att_run.font.color.rgb = _NAVY

    att_table = doc.add_table(rows=1, cols=4)
    att_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(att_table)
    headers = ("Director / Speaker", "Designation", "Turns", "Talk Time")
    for idx, col_title in enumerate(headers):
        cell = att_table.rows[0].cells[idx]
        _set_cell_margins(cell)
        _set_cell_shading(cell, "0F2A4D")
        _format_cell_text(cell, col_title, bold=True, color=RGBColor(255, 255, 255), size_pt=9.5)

    if attendees:
        for row_idx, att in enumerate(attendees):
            row_cells = att_table.add_row().cells
            speaker_label = str(att.get("speaker_name") or att.get("speaker_id") or "Unknown")
            desig = str(att.get("designation") or "--")
            turns = str(att.get("turns_count") if att.get("turns_count") is not None else 0)
            talk_str = _format_duration_label(float(att.get("talk_time_sec") or 0.0))
            bg = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
            for c_idx, val in enumerate((speaker_label, desig, turns, talk_str)):
                _set_cell_margins(row_cells[c_idx])
                _set_cell_shading(row_cells[c_idx], bg)
                _format_cell_text(row_cells[c_idx], val, bold=(c_idx == 0), color=_DARK, size_pt=9.5)
    else:
        empty_cells = att_table.add_row().cells
        for c_idx, val in enumerate(("No identified speakers recorded", "--", "0", "0.0s")):
            _set_cell_margins(empty_cells[c_idx])
            _format_cell_text(empty_cells[c_idx], val, color=_SLATE, size_pt=9.5)

    # Section 2: Discussion Transcript
    trans_heading = doc.add_paragraph()
    trans_heading.paragraph_format.space_before = Pt(14)
    trans_heading.paragraph_format.space_after = Pt(6)
    trans_run = trans_heading.add_run("DISCUSSION TRANSCRIPT")
    trans_run.bold = True
    trans_run.font.size = Pt(11.5)
    trans_run.font.color.rgb = _NAVY

    if not blocks:
        empty_p = doc.add_paragraph()
        empty_run = empty_p.add_run("No spoken dialogue blocks recorded.")
        empty_run.italic = True
        empty_run.font.color.rgb = _SLATE
    else:
        for block in blocks:
            hdr_p = doc.add_paragraph()
            hdr_p.paragraph_format.space_before = Pt(8)
            hdr_p.paragraph_format.space_after = Pt(2)
            hdr_p.paragraph_format.keep_with_next = True

            ts_run = hdr_p.add_run(f"[{block.start_time} - {block.end_time}] ")
            ts_run.bold = True
            ts_run.font.size = Pt(9.5)
            ts_run.font.color.rgb = _SLATE

            spk_run = hdr_p.add_run(_xml_safe_text(block.speaker_name))
            spk_run.bold = True
            spk_run.font.size = Pt(10.5)
            spk_run.font.color.rgb = _NAVY

            if block.designation:
                des_run = hdr_p.add_run(_xml_safe_text(f" ({block.designation})"))
                des_run.font.size = Pt(9.5)
                des_run.font.color.rgb = _SLATE

            body_p = doc.add_paragraph()
            body_p.paragraph_format.left_indent = Inches(0.2)
            body_p.paragraph_format.space_before = Pt(0)
            body_p.paragraph_format.space_after = Pt(4)
            body_run = body_p.add_run(_xml_safe_text(block.text))
            body_run.font.size = Pt(10.5)
            body_run.font.color.rgb = _DARK

    logger.info(f"Generating .docx export for meeting {meeting_id} at {output_path}")
    return _atomic_write_file(output_path, lambda tmp: doc.save(str(tmp)))


class _ArchivalPDF(FPDF):
    """Corporate PDF renderer with automatic Unicode font binding and archival pagination."""

    def __init__(
        self,
        *,
        header_title: str = "MINUTES OF THE BOARD MEETING",
        footer_note: str = "Confidential -- BoardMeet 360 Archival Minutes",
        custom_font_path: Optional[Union[str, Path]] = None,
    ):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.header_title = header_title
        self.footer_note = footer_note
        self.unicode_enabled = False
        self.font_family_name = "Helvetica"

        self.set_margins(left=16, top=16, right=16)
        self.set_auto_page_break(auto=True, margin=18)
        self.alias_nb_pages()

        reg_path, bold_path = _find_unicode_fonts(custom_font_path)
        if reg_path:
            try:
                self.add_font("BoardUni", style="", fname=reg_path)
                self.add_font("BoardUni", style="B", fname=bold_path or reg_path)
                self.add_font("BoardUni", style="I", fname=reg_path)
                self.font_family_name = "BoardUni"
                self.unicode_enabled = True

                fb_reg, fb_bold = _find_fallback_unicode_fonts(exclude_reg_path=reg_path)
                if fb_reg and hasattr(self, "set_fallback_fonts"):
                    try:
                        self.add_font("BoardFallback", style="", fname=fb_reg)
                        self.add_font("BoardFallback", style="B", fname=fb_bold or fb_reg)
                        self.add_font("BoardFallback", style="I", fname=fb_reg)
                        self.set_fallback_fonts(["BoardFallback"], exact_match=False)
                    except Exception as fb_exc:
                        logger.warning(f"Failed to register fallback script font '{fb_reg}': {fb_exc}")

                # Enable HarfBuzz shaping when available so Devanagari matras/conjuncts shape properly
                if hasattr(self, "set_text_shaping"):
                    try:
                        import uharfbuzz  # noqa: F401
                        self.set_text_shaping(True)
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning(f"Failed to register Unicode font '{reg_path}': {exc}. Using Latin fallback.")
                self.font_family_name = "Helvetica"
                self.unicode_enabled = False

    def safe_text(self, text: str) -> str:
        if self.unicode_enabled:
            return text or ""
        return _sanitize_for_latin(text or "")

    def set_doc_font(self, style: str = "", size: int = 10) -> None:
        self.set_font(self.font_family_name, style=style, size=size)

    @staticmethod
    def _truncate_line(text: str, max_chars: int = 85) -> str:
        val = (text or "").strip()
        if len(val) <= max_chars:
            return val
        return val[: max_chars - 3] + "..."

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_y(8)
        self.set_doc_font("B", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            self.epw,
            5,
            self.safe_text(self._truncate_line(self.header_title, 90)),
            align="L",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.set_y(16)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y() - 1, self.w - self.r_margin, self.get_y() - 1)
        self.set_doc_font("", 8)
        self.set_text_color(100, 116, 139)
        self.cell(self.epw * 0.75, 5, self.safe_text(self._truncate_line(self.footer_note, 88)), align="L")
        self.cell(
            self.epw * 0.25,
            5,
            self.safe_text(f"Page {self.page_no()} of {{nb}}"),
            align="R",
        )

    def write_wrapped_line(
        self,
        text: str,
        *,
        style: str = "",
        size: int = 10,
        color: Tuple[int, int, int] = (30, 41, 59),
        line_height: float = 5.5,
        indent_mm: float = 0.0,
    ) -> None:
        self.set_x(self.l_margin + indent_mm)
        self.set_doc_font(style, size)
        self.set_text_color(*color)
        avail_w = max(20.0, self.epw - indent_mm)
        self.multi_cell(
            avail_w,
            line_height,
            self.safe_text(text),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            wrapmode="WORD",
        )

    def render_table(self, rows: List[List[str]], has_header: bool = True) -> None:
        if not rows:
            return
        num_cols = max(len(r) for r in rows)
        if num_cols <= 0:
            return

        if num_cols == 2:
            col_widths = (self.epw * 0.30, self.epw * 0.70)
        elif num_cols == 4:
            col_widths = (self.epw * 0.36, self.epw * 0.32, self.epw * 0.14, self.epw * 0.18)
        else:
            col_widths = tuple([self.epw / num_cols] * num_cols)

        self.set_draw_color(203, 213, 225)
        self.set_doc_font("", 9)
        self.set_text_color(30, 41, 59)

        with self.table(
            col_widths=col_widths,
            text_align="LEFT",
            first_row_as_headings=has_header,
            padding=2,
        ) as tbl:
            for r_idx, row_vals in enumerate(rows):
                padded = list(row_vals) + [""] * (num_cols - len(row_vals))
                if has_header and r_idx == 0:
                    self.set_doc_font("B", 9)
                    self.set_fill_color(15, 42, 77)
                    self.set_text_color(255, 255, 255)
                elif not has_header and num_cols == 2:
                    self.set_doc_font("", 9)
                    self.set_text_color(30, 41, 59)
                else:
                    self.set_doc_font("", 9)
                    self.set_fill_color(248, 250, 252) if r_idx % 2 == 1 else self.set_fill_color(255, 255, 255)
                    self.set_text_color(30, 41, 59)

                row_obj = tbl.row()
                for c_idx, val in enumerate(padded[:num_cols]):
                    if not has_header and num_cols == 2 and c_idx == 0:
                        self.set_doc_font("B", 9)
                        self.set_fill_color(241, 245, 249)
                    elif not has_header and num_cols == 2 and c_idx == 1:
                        self.set_doc_font("", 9)
                        self.set_fill_color(255, 255, 255)
                    row_obj.cell(self.safe_text(val))


def _iter_docx_body_elements(doc: Document) -> Iterable[Union[Paragraph, Table]]:
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, doc)
        elif tag == "tbl":
            yield Table(child, doc)


def export_mom_pdf(
    docx_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    font_path: Optional[Union[str, Path]] = None,
    footer_note: Optional[str] = None,
) -> Path:
    """Convert a generated .docx MoM file into a formatted archival .pdf atomically."""
    src_docx = Path(docx_path)
    if not src_docx.is_file():
        raise FileNotFoundError(f"Source DOCX file not found: '{src_docx}'")

    doc = Document(str(src_docx))

    header_title = "MINUTES OF THE BOARD MEETING"
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            header_title = txt
            break

    footer_text = footer_note
    if not footer_text and doc.sections:
        raw_footer = doc.sections[0].footer.paragraphs[0].text.strip()
        if raw_footer:
            footer_text = raw_footer
    footer_text = footer_text or "Confidential -- BoardMeet 360 Archival Minutes"

    pdf = _ArchivalPDF(
        header_title=header_title,
        footer_note=footer_text,
        custom_font_path=font_path,
    )
    pdf.add_page()

    first_non_empty_seen = False
    second_title_seen = False

    for element in _iter_docx_body_elements(doc):
        if isinstance(element, Table):
            rows = [[cell.text.strip() for cell in row.cells] for row in element.rows]
            # 2-col key-value metadata tables use column-0 labels instead of a top header row
            is_kv_meta = len(rows) > 0 and len(rows[0]) == 2 and rows[0][0].lower() in (
                "meeting id",
                "date & time",
                "title",
                "status",
            )
            pdf.ln(2)
            pdf.render_table(rows, has_header=not is_kv_meta)
            pdf.ln(3)
            continue

        text = element.text.strip()
        if not text:
            continue

        if not first_non_empty_seen:
            first_non_empty_seen = True
            pdf.write_wrapped_line(text, style="B", size=15, color=(15, 42, 77), line_height=7.5)
            continue

        if not second_title_seen:
            second_title_seen = True
            pdf.write_wrapped_line(text, style="B", size=12, color=(71, 85, 105), line_height=6.5)
            pdf.set_draw_color(15, 42, 77)
            pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
            pdf.ln(3)
            continue

        if element.paragraph_format.left_indent is None and text.isupper() and len(text) <= 60:
            pdf.ln(3)
            pdf.write_wrapped_line(text, style="B", size=11, color=(15, 42, 77), line_height=6.0)
            pdf.ln(1)
        elif element.paragraph_format.left_indent is None and text.startswith("[") and "]" in text[:25]:
            pdf.ln(2)
            pdf.write_wrapped_line(text, style="B", size=10, color=(15, 42, 77), line_height=5.5)
        elif text == "No spoken dialogue blocks recorded.":
            pdf.write_wrapped_line(text, style="I", size=10, color=(100, 116, 139), line_height=5.5)
        else:
            indent = 5.0 if (element.paragraph_format.left_indent is not None) else 0.0
            pdf.write_wrapped_line(text, style="", size=10, color=(30, 41, 59), line_height=5.2, indent_mm=indent)

    logger.info(f"Generating .pdf export at {output_path} (unicode={pdf.unicode_enabled})")
    return _atomic_write_file(output_path, lambda tmp: pdf.output(str(tmp)))


def export_mom_pdf_from_blocks(
    meeting_id: str,
    title: str,
    date_str: str,
    blocks: List[MoMBlock],
    output_path: Union[str, Path],
    *,
    attendees_summary: Optional[List[Dict[str, Any]]] = None,
    glossary_stats: Optional[Dict[str, Any]] = None,
    stt_provider: Optional[str] = None,
    duration_str: Optional[str] = None,
    meeting_status: str = "completed",
    font_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Directly render structured MoMBlocks into an archival .pdf without intermediate DOCX."""
    attendees = (
        list(attendees_summary)
        if attendees_summary is not None
        else compute_speaker_summary(blocks)
    )
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf = _ArchivalPDF(
        header_title=f"MINUTES OF THE BOARD MEETING -- {title or meeting_id}",
        footer_note=f"Confidential -- BoardMeet 360 Archival Minutes | Meeting ID: {meeting_id} | {generated_utc}",
        custom_font_path=font_path,
    )
    pdf.add_page()

    pdf.write_wrapped_line("MINUTES OF THE BOARD MEETING", style="B", size=15, color=(15, 42, 77), line_height=7.5)
    pdf.write_wrapped_line(title or f"Board Meeting ({meeting_id})", style="B", size=12, color=(71, 85, 105), line_height=6.5)
    pdf.set_draw_color(15, 42, 77)
    pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
    pdf.ln(4)

    meta_rows = [
        [k, v]
        for k, v in _build_metadata_rows(
            meeting_id,
            date_str,
            blocks,
            attendees,
            meeting_status=meeting_status,
            duration_str=duration_str,
            stt_provider=stt_provider,
            glossary_stats=glossary_stats,
        )
    ]
    pdf.render_table(meta_rows, has_header=False)
    pdf.ln(4)

    pdf.write_wrapped_line("ATTENDEES & PARTICIPATION SUMMARY", style="B", size=11, color=(15, 42, 77), line_height=6.0)
    pdf.ln(1)
    att_rows: List[List[str]] = [["Director / Speaker", "Designation", "Turns", "Talk Time"]]
    if attendees:
        for att in attendees:
            att_rows.append(
                [
                    str(att.get("speaker_name") or att.get("speaker_id") or "Unknown"),
                    str(att.get("designation") or "--"),
                    str(att.get("turns_count") if att.get("turns_count") is not None else 0),
                    _format_duration_label(float(att.get("talk_time_sec") or 0.0)),
                ]
            )
    else:
        att_rows.append(["No identified speakers recorded", "--", "0", "0.0s"])
    pdf.render_table(att_rows, has_header=True)
    pdf.ln(4)

    pdf.write_wrapped_line("DISCUSSION TRANSCRIPT", style="B", size=11, color=(15, 42, 77), line_height=6.0)
    pdf.ln(1)

    if not blocks:
        pdf.write_wrapped_line("No spoken dialogue blocks recorded.", style="I", size=10, color=(100, 116, 139), line_height=5.5)
    else:
        for block in blocks:
            desig_suffix = f" ({block.designation})" if block.designation else ""
            header_line = f"[{block.start_time} - {block.end_time}] {block.speaker_name}{desig_suffix}"
            pdf.ln(1.5)
            pdf.write_wrapped_line(header_line, style="B", size=10, color=(15, 42, 77), line_height=5.5)
            pdf.write_wrapped_line(block.text, style="", size=10, color=(30, 41, 59), line_height=5.2, indent_mm=5.0)

    logger.info(f"Generating direct .pdf export for meeting {meeting_id} at {output_path}")
    return _atomic_write_file(output_path, lambda tmp: pdf.output(str(tmp)))
