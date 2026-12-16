from pathlib import Path
from unittest.mock import patch

from docx import Document
import pymupdf
import pytest

from boardmeet_stt.mom import (
    export_mom_docx,
    export_mom_pdf,
    export_mom_pdf_from_blocks,
)
from boardmeet_stt.schemas.schemas import MoMBlock, WordTimestamp


def test_export_mom_docx_and_pdf_corporate_structure(tmp_path):
    """Verify corporate .docx generation and .docx -> .pdf archival conversion via PyMuPDF."""
    blocks = [
        MoMBlock(
            speaker_name="Mr. Rajesh Deshmukh",
            designation="MD & CEO",
            start_time="00:05",
            end_time="00:18",
            text="नमस्कार directors, EBITDA grew by 18% while NPA dropped.",
            words=[WordTimestamp(word="EBITDA", start=5.0, end=5.5)],
        ),
        MoMBlock(
            speaker_name="Mrs. Priya Sharma",
            designation="CFO",
            start_time="00:19",
            end_time="00:34",
            text="CASA deposits crossed targets and CAPEX remains disciplined.",
        ),
    ]
    attendees = [
        {
            "speaker_name": "Mrs. Priya Sharma",
            "designation": "CFO",
            "turns_count": 1,
            "talk_time_sec": 15.0,
        },
        {
            "speaker_name": "Mr. Rajesh Deshmukh",
            "designation": "MD & CEO",
            "turns_count": 1,
            "talk_time_sec": 13.0,
        },
    ]

    docx_path = tmp_path / "meeting_exp_01.docx"
    pdf_path = tmp_path / "meeting_exp_01.pdf"

    returned_docx = export_mom_docx(
        meeting_id="mtg_exp_01",
        title="Q4 FY26 Board of Directors Meeting",
        date_str="2026-12-03 10:30 IST",
        blocks=blocks,
        output_path=docx_path,
        attendees_summary=attendees,
        glossary_stats={"total_replacements": 3},
        stt_provider="sarvam_ws",
        duration_str="00:05 - 00:34",
    )

    assert returned_docx == docx_path
    assert docx_path.is_file()
    assert docx_path.read_bytes()[:2] == b"PK"
    assert not docx_path.with_suffix(".tmp.docx").exists()

    parsed_doc = Document(str(docx_path))
    doc_text = "\n".join(p.text for p in parsed_doc.paragraphs)
    table_text = "\n".join(
        cell.text for tbl in parsed_doc.tables for row in tbl.rows for cell in row.cells
    )
    combined_docx = f"{doc_text}\n{table_text}"

    assert "MINUTES OF THE BOARD MEETING" in combined_docx
    assert "Q4 FY26 Board of Directors Meeting" in combined_docx
    assert "mtg_exp_01" in combined_docx
    assert "sarvam_ws" in combined_docx
    assert "3 term replacements applied" in combined_docx
    assert "Mr. Rajesh Deshmukh" in combined_docx
    assert "MD & CEO" in combined_docx
    assert "[00:05 - 00:18]" in combined_docx
    assert "नमस्कार directors, EBITDA grew by 18% while NPA dropped." in combined_docx
    assert "CASA deposits crossed targets" in combined_docx

    # Convert .docx -> archival .pdf and extract text with PyMuPDF
    returned_pdf = export_mom_pdf(docx_path, pdf_path)
    assert returned_pdf == pdf_path
    assert pdf_path.is_file()
    assert pdf_path.read_bytes()[:5] == b"%PDF-"
    assert not pdf_path.with_suffix(".tmp.pdf").exists()

    with pymupdf.open(str(pdf_path)) as pdf_doc:
        assert pdf_doc.page_count >= 1
        pdf_text = "\n".join(page.get_text() for page in pdf_doc)

    assert "MINUTES OF THE BOARD MEETING" in pdf_text
    assert "Q4 FY26 Board of Directors Meeting" in pdf_text
    assert "mtg_exp_01" in pdf_text
    assert "Mr. Rajesh Deshmukh" in pdf_text
    assert "EBITDA grew by 18%" in pdf_text
    assert "CASA deposits crossed targets" in pdf_text
    assert "Page 1 of" in pdf_text


def test_export_mom_pdf_from_blocks_multipage_and_long_token_wrap(tmp_path):
    """Direct PDF renderer wraps unbroken tokens cleanly and paginates multi-page transcripts."""
    long_ref = "REF_" + ("A1B2C3D4E5" * 12)
    blocks = [
        MoMBlock(
            speaker_name=f"Director {idx % 3 + 1}",
            designation="Board Member",
            start_time=f"{idx:02d}:00",
            end_time=f"{idx:02d}:45",
            text=f"Agenda item {idx}: Reviewing CRAR compliance, CASA mix, and reference {long_ref}. " * 3,
        )
        for idx in range(1, 32)
    ]

    out_pdf = tmp_path / "direct_multipage.pdf"
    export_mom_pdf_from_blocks(
        meeting_id="mtg_long_02",
        title="Annual Strategy & Risk Review",
        date_str="2026-12-03 11:00 IST",
        blocks=blocks,
        output_path=out_pdf,
    )

    assert out_pdf.is_file()
    assert out_pdf.read_bytes()[:5] == b"%PDF-"
    with pymupdf.open(str(out_pdf)) as pdf_doc:
        total_pages = pdf_doc.page_count
        assert total_pages >= 2
        page1_text = pdf_doc[0].get_text()
        last_page_text = pdf_doc[-1].get_text()

    assert "Page 1 of" in page1_text
    assert f"Page {total_pages} of {total_pages}" in last_page_text
    assert "Agenda item 31" in last_page_text


def test_exporter_empty_blocks_missing_source_and_latin_fallback(tmp_path):
    """Empty dialogue exports cleanly, missing docx raises FileNotFoundError, and no-TTF fallback never crashes."""
    empty_docx = tmp_path / "empty.docx"
    empty_pdf = tmp_path / "empty.pdf"

    export_mom_docx(
        meeting_id="mtg_empty",
        title="Cancelled Session",
        date_str="2026-12-03",
        blocks=[],
        output_path=empty_docx,
    )
    parsed_empty = Document(str(empty_docx))
    assert any("No spoken dialogue blocks recorded." in p.text for p in parsed_empty.paragraphs)

    export_mom_pdf(empty_docx, empty_pdf)
    with pymupdf.open(str(empty_pdf)) as pdf_doc:
        assert "No spoken dialogue blocks recorded." in pdf_doc[0].get_text()

    with pytest.raises(FileNotFoundError):
        export_mom_pdf(tmp_path / "does_not_exist.docx", tmp_path / "out.pdf")

    # Simulate minimal container without system TTF fonts -> Latin fallback must not raise UnicodeEncodeError
    special_docx = tmp_path / "special.docx"
    special_pdf = tmp_path / "special_latin.pdf"
    special_blocks = [
        MoMBlock(
            speaker_name="Mr. Rao",
            designation="ID",
            start_time="00:00",
            end_time="00:08",
            text="Mr. Rao — ‘EBITDA’ & “CASA” सुधारला।",
        )
    ]
    export_mom_docx("mtg_sp", "Special Chars", "2026-12-03", special_blocks, special_docx)

    with patch("boardmeet_stt.mom.exporter._find_unicode_fonts", return_value=(None, None)):
        export_mom_pdf(special_docx, special_pdf)

    assert special_pdf.is_file()
    assert special_pdf.read_bytes()[:5] == b"%PDF-"
    with pymupdf.open(str(special_pdf)) as pdf_doc:
        extracted = pdf_doc[0].get_text()
        assert "EBITDA" in extracted
        assert "CASA" in extracted


def test_exporter_xml_control_chars_none_metrics_and_no_temp_leftovers(tmp_path):
    """XML-illegal control bytes and explicit None metrics export safely without temp artifacts."""
    dirty_blocks = [
        MoMBlock(
            speaker_name="Dr. Patil\x00",
            designation="ED\x07",
            start_time="00:01",
            end_time="00:05",
            text="Reviewed\x1b EBITDA targets safely.",
        )
    ]
    attendees_with_nones = [
        {
            "speaker_name": "Dr. Patil",
            "designation": None,
            "turns_count": None,
            "talk_time_sec": None,
        }
    ]
    out_docx = tmp_path / "dirty_safe.docx"
    out_pdf = tmp_path / "dirty_safe.pdf"

    export_mom_docx(
        meeting_id="mtg_ctrl\x00_01",
        title="Audit\x07 Review",
        date_str="2026-12-03",
        blocks=dirty_blocks,
        output_path=out_docx,
        attendees_summary=attendees_with_nones,
    )
    export_mom_pdf(out_docx, out_pdf)

    assert out_docx.is_file()
    assert out_pdf.is_file()
    assert list(tmp_path.glob("*.tmp*")) == []
    parsed = Document(str(out_docx))
    assert any("Reviewed EBITDA targets safely." in p.text for p in parsed.paragraphs)


def test_exporter_prioritizes_latin_primary_font_and_pairs_devanagari_fallback(tmp_path):
    """Ensure Linux NotoSansDevanagari is used as fallback rather than replacing Latin primary glyphs."""
    from boardmeet_stt.mom import exporter

    linux_noto_idx = next(
        i for i, (reg, _) in enumerate(exporter._FONT_CANDIDATES)
        if "NotoSans-Regular.ttf" in reg
    )
    linux_deva_idx = next(
        i for i, (reg, _) in enumerate(exporter._FONT_CANDIDATES)
        if "NotoSansDevanagari-Regular.ttf" in reg
    )
    assert linux_noto_idx < linux_deva_idx

    fallback_regs = [reg for reg, _ in exporter._FALLBACK_SCRIPT_FONT_CANDIDATES]
    assert any("NotoSansDevanagari-Regular.ttf" in reg for reg in fallback_regs)

    # Verify mixed English + Devanagari renders cleanly without breaking mid-word across lines
    mixed_blocks = [
        MoMBlock(
            speaker_name="Mr. Prince Kumar Sahu",
            designation="Developer",
            start_time="00:02",
            end_time="00:16",
            text="Hello My name is Prince Kumar Sahu मैं अभी recently Globalix कंपनी में work कर रहा हूँ.",
        )
    ]
    out_pdf = tmp_path / "mixed_script.pdf"
    exporter.export_mom_pdf_from_blocks(
        meeting_id="mtg_mixed_script",
        title="Code-Mixed PDF Verification",
        date_str="2026-12-08 07:31 UTC",
        blocks=mixed_blocks,
        output_path=out_pdf,
    )
    with pymupdf.open(str(out_pdf)) as pdf_doc:
        extracted = "\n".join(page.get_text() for page in pdf_doc)
    assert "Hello My name is Prince Kumar Sahu" in extracted
    assert "Globalix" in extracted
    assert "recently" in extracted
