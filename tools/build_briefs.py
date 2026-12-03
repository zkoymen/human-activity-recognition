"""Assemble the team briefs into one printable document for the group chat.

The individual briefs stay as markdown in docs/tasks/; this script renders the
combined text into a single .docx that can be attached to a message.

Run: python tools/build_briefs.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "docs" / "tasks"
OUTPUT = ROOT / "docs" / "tasks" / "team_briefs.docx"

ORDER = [
    "00-README.md",
    "01-data-and-audit.md",
    "02-pipeline-and-protocol.md",
    "03-models-and-tuning.md",
    "04-feature-selection.md",
    "05-evaluation-and-report.md",
]


def configure(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.line_spacing = 1.12

    for level, size in ((1, 17), (2, 13), (3, 11.5)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
        style.paragraph_format.space_before = Pt(12 if level == 1 else 9)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.keep_with_next = True

    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)


def add_rich_paragraph(doc: Document, text: str) -> None:
    """Handle inline `code` and **bold** without pulling in a markdown library."""
    paragraph = doc.add_paragraph()
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position : match.start()])
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


def render_table(doc: Document, rows: list[str]) -> None:
    cells = [
        [cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows
    ]
    cells = [row for row in cells if not set("".join(row)) <= set("-: ")]
    if not cells:
        return
    width = max(len(row) for row in cells)
    table = doc.add_table(rows=0, cols=width)
    table.style = "Light Grid Accent 1"
    for index, row in enumerate(cells):
        row_cells = table.add_row().cells
        # Rows must not break across pages, and the header must repeat.
        trPr = row_cells[0]._tc.getparent().get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        trPr.append(cant_split)
        if index == 0:
            marker = OxmlElement("w:tblHeader")
            trPr.append(marker)
        for column, value in enumerate(row[:width]):
            # Markdown emphasis inside a cell is rendered, not printed.
            cell_bold = value.startswith("**") and value.endswith("**")
            value = value.replace("**", "").replace("`", "")
            row_cells[column].text = ""
            run = row_cells[column].paragraphs[0].add_run(value)
            run.font.size = Pt(9)
            if index == 0 or cell_bold:
                run.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def render_markdown(doc: Document, path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    in_code = False
    code_block: list[str] = []

    while index < len(lines):
        line = lines[index]

        if line.strip().startswith("```"):
            if in_code:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.6)
                paragraph.paragraph_format.space_after = Pt(8)
                paragraph.paragraph_format.line_spacing = 1.0
                run = paragraph.add_run("\n".join(code_block))
                run.font.name = "Consolas"
                run.font.size = Pt(9)
                code_block = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue

        if in_code:
            code_block.append(line)
            index += 1
            continue

        if line.startswith("|"):
            block = []
            while index < len(lines) and lines[index].startswith("|"):
                block.append(lines[index])
                index += 1
            render_table(doc, block)
            continue

        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            doc.add_heading(heading.group(2).strip(), level=min(level, 3))
            index += 1
            continue

        if line.strip() == "---":
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            index += 1
            continue

        bullet = re.match(r"^[-*]\s+(.*)$", line)
        number = re.match(r"^\d+\.\s+(.*)$", line)
        checkbox = re.match(r"^-\s+\[\s?\]\s+(.*)$", line)

        if checkbox:
            add_rich_paragraph(doc, "☐  " + checkbox.group(1))
            index += 1
            continue
        if bullet:
            paragraph = doc.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.space_after = Pt(3)
            add_runs_to(paragraph, bullet.group(1))
            index += 1
            continue
        if number:
            # Numbered lists restart per section: a single "List Number" style would
            # run 1..N across the whole document and reach 40+ by the last brief.
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.8)
            paragraph.paragraph_format.first_line_indent = Cm(-0.5)
            paragraph.paragraph_format.space_after = Pt(3)
            marker = re.match(r"^(\d+)\.", line).group(1)
            paragraph.add_run(f"{marker}.	")
            add_runs_to(paragraph, number.group(1))
            index += 1
            continue

        if line.strip():
            # A markdown paragraph may be wrapped over several source lines; join
            # them before rendering so emphasis markers that span a line break work.
            block = [line.strip()]
            index += 1
            while index < len(lines):
                nxt = lines[index]
                if (not nxt.strip() or nxt.startswith(("#", "|", "`", "-", "*", ">"))
                        or re.match(r"^\d+\.\s", nxt)):
                    break
                block.append(nxt.strip())
                index += 1
            add_rich_paragraph(doc, " ".join(block))
            continue
        index += 1

    if code_block:
        paragraph = doc.add_paragraph()
        run = paragraph.add_run("\n".join(code_block))
        run.font.name = "Consolas"
        run.font.size = Pt(9)


def add_runs_to(paragraph, text: str) -> None:
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position : match.start()])
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


def build() -> Path:
    doc = Document()
    configure(doc)

    for position, name in enumerate(ORDER):
        render_markdown(doc, TASKS / name)
        if position < len(ORDER) - 1:
            doc.add_page_break()

    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"saved {path.relative_to(ROOT)}")
