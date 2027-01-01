"""Editable and print renderers. Only the selected document engine is imported."""
from .progress import track
import re
from textwrap import shorten
from xml.sax.saxutils import escape

import pandas as pd

from .reporting import _flat, _number

NAVY, TEAL, SKY, PALE, INK, WHITE = "122F49", "00766B", "D6E6F0", "F0F6FA", "183853", "FFFFFF"


def _excerpt(page, rows=8):
    """Extract a compact table preview with no more than the requested number of rows for paginated
    reports.

    Parameters
    ----------
    page : ReportPage
        Report section being condensed for the chosen document format.
    rows : int, default=8
        Maximum number of displayed records.
    """
    data = page.display.iloc[:rows, :6]
    header = [str(c) for c in data]
    body = [[_number(v) for v in row] for row in data.itertuples(index=False, name=None)]
    return header, body


def _note(page, n):
    """Describe the size of the displayed excerpt relative to the page's full diagnostic table.

    Parameters
    ----------
    page : ReportPage
        Report section being condensed for the chosen document format.
    n : int
        Number of observations.
    """
    return f"Synthèse · {n} lignes sur {len(page.display)}    /    Détail dans les éditions HTML et Excel"


def _excel(report, path):
    """Write report pages and their full tables to the target Excel workbook, preserving numeric
    cells.

    Parameters
    ----------
    report : RiskReport
        Prepared sections to render in document order.
    path : str or Path
        Local file location, resolved from the working directory when relative.
    """
    with pd.ExcelWriter(path, engine="xlsxwriter", engine_kwargs={"options":{
            "strings_to_urls": False, "strings_to_formulas": False}}) as writer:
        w = writer.book
        def style(**kwargs):
            """Create a workbook-owned cell format from the supplied presentation settings.

            Parameters
            ----------
            **kwargs : dict
                Named arguments forwarded to the underlying operation.
            """
            return w.add_format(dict(font_name="Calibri", valign="vcenter", **kwargs))
        title = style(font_size=17, bold=True, font_color=WHITE, bg_color=NAVY)
        head = style(font_size=11, bold=True, font_color=WHITE, bg_color=TEAL)
        link = style(font_color=TEAL, underline=True)
        number = style(num_format="#,##0.0000;[Red](#,##0.0000);0")
        wrap = style(text_wrap=True)
        alert = style(bg_color="FCE6DB", font_color="8B3513", bold=True)
        contents = w.add_worksheet("Sommaire")
        contents.hide_gridlines(2)
        contents.set_column("A:A", 27)
        contents.set_column("B:B", 48)
        contents.set_column("C:C", 12)
        contents.merge_range("A1:C1", report.title, title)
        contents.set_row(0, 40)
        contents.merge_range("A2:C2", report.subtitle, wrap)
        contents.set_row(1, 38)
        contents.write_row(3, 0, ["Section", "Table", "Lignes"], head)
        contents.freeze_panes(4, 0)
        pos = 4
        for page in track(report.pages, "Classeur"):
            for name, frame in page.tables.items():
                table = _flat(frame)
                if not len(table.columns):
                    continue
                if len(table) > 1048570 or any(table[c].astype(str).str.len().max() > 32767
                                              for c in table if len(table)):
                    raise ValueError("Excel limits exceeded. Aggregate the input first.")
                key = str(pos-3).zfill(2)+" "+re.sub(r"[^\w -]", "", name)[:26]
                for col in table.select_dtypes(include=["datetimetz"]):
                    table[col] = table[col].astype(str)
                table.to_excel(writer, sheet_name=key, startrow=5, index=False, header=False)
                sheet = writer.sheets[key]
                sheet.hide_gridlines(2)
                sheet.freeze_panes(5, 1)
                sheet.set_zoom(90)
                sheet.set_tab_color("#"+TEAL)
                sheet.merge_range(0, 0, 0, max(3, len(table.columns)-1), page.title+"   /   "+name, title)
                sheet.set_row(0, 34)
                sheet.write_url(1, 0, "internal:Sommaire!A1", link, "Sommaire")
                sheet.write_row(4, 0, [str(c) for c in table], head)
                sheet.set_row(4, 24)
                for j, field in enumerate(table):
                    col = table[field]
                    size = max(len(str(field))+5, 16, *(len(str(s)) for s in col.head(150)))
                    fmt = number if pd.api.types.is_float_dtype(col) else wrap if size > 55 else None
                    sheet.set_column(j, j, min(size+1, 65), fmt)
                    if size > 55:
                        for k, s in enumerate(col):
                            h = min(390, 16*(1+len(str(s))//54))
                            if h > 16:
                                sheet.set_row(k+5, h)
                if len(table):
                    sheet.autofilter(4, 0, 4+len(table), len(table.columns)-1)
                    sheet.conditional_format(5, 0, 4+len(table), len(table.columns)-1,
                        {"type":"cell", "criteria":"==", "value":'"review"', "format":alert})
                    for column in ("status","reported_status"):
                        if column in table:
                            j = table.columns.get_loc(column)
                            for state in ("fail","watch","unavailable","écart","indisponible"):
                                sheet.conditional_format(5,j,4+len(table),j,
                                    {"type":"cell","criteria":"==","value":f'"{state}"',"format":alert})
                contents.write(pos, 0, page.title)
                contents.write_url(pos, 1, f"internal:'{key}'!A1", link, name)
                contents.write(pos, 2, len(table))
                contents.set_row(pos, 21)
                pos += 1


def _word(report, path):
    """Render the risk review as a Word document with page headings, key facts and table excerpts.

    Parameters
    ----------
    report : RiskReport
        Prepared sections to render in document order.
    path : str or Path
        Local file location, resolved from the working directory when relative.
    """
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(1.7)
    section.top_margin = section.bottom_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10)
    normal.font.color.rgb = RGBColor.from_string(INK)
    section.header.paragraphs[0].text = "POLYSTAT    /    DOSSIER MÉTHODOLOGIQUE"
    section.footer.paragraphs[0].text = "Usage interne     •     "+report.subtitle
    for i, page in enumerate(track(report.pages, "Document"), 1):
        if i > 1:
            doc.add_page_break()
        tag = doc.add_paragraph().add_run(f"{i:02}    /    {report.title}")
        tag.bold, tag.font.color.rgb = True, RGBColor.from_string(TEAL)
        doc.add_heading(page.title, 0)
        doc.add_paragraph(page.narrative)
        for k, v in page.facts.items():
            line = doc.add_paragraph()
            line.add_run(k+"     ").bold = True
            line.add_run(_number(v))
        header, rows = _excerpt(page, 14)
        if header:
            t = doc.add_table(rows=0, cols=len(header))
            for j, row in enumerate([header]+rows):
                tr = t.add_row()
                if not j:
                    tr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for c, text in zip(tr.cells, row):
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), NAVY if not j else PALE if j%2 else WHITE)
                    c._tc.get_or_add_tcPr().append(shade)
                    para = c.paragraphs[0]
                    para.paragraph_format.space_before = para.paragraph_format.space_after = Pt(4)
                    run = para.add_run(text)
                    run.font.size = Pt(9)
                    run.bold = not j
                    run.font.color.rgb = RGBColor.from_string(WHITE if not j else INK)
        doc.add_paragraph(_note(page, len(rows)), style="Caption")
    doc.save(path)


def _pdf(report, path):
    """Build a paginated PDF risk review from the report's facts, narrative and diagnostic excerpts.

    Parameters
    ----------
    report : RiskReport
        Prepared sections to render in document order.
    path : str or Path
        Local file location, resolved from the working directory when relative.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
    width, height = landscape(A4)
    content = width-88
    rgb = lambda color: colors.HexColor("#"+color)
    def para(text, size=10, color=INK, bold=False):
        """Create a styled PDF paragraph with escaped text and the requested type size, color and
        emphasis.

        Parameters
        ----------
        text : str
            Text content to typeset.
        size : float, default=10
            Font size in points.
        color : str, default=INK
            Foreground or background color used by the renderer.
        bold : bool, default=False
            Use a bold font for emphasis.
        """
        return Paragraph(escape(str(text)), ParagraphStyle("body", fontName="Helvetica-Bold" if bold else "Helvetica",
                         textColor=rgb(color), fontSize=size, leading=size*1.28))
    def frame(c, doc):
        """Draw recurring page furniture and pagination on the supplied PDF canvas.

        Parameters
        ----------
        c : object
            PDF canvas being drawn.
        doc : object
            PDF document holding page size and current position.
        """
        c.setFillColor(rgb(NAVY))
        c.rect(0, height-47, width, 47, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 11)
        c.setFillColor(colors.white)
        c.drawString(44, height-29, "POLYSTAT     /     "+shorten(report.title, 85))
        c.setFont("Helvetica", 9)
        c.drawRightString(width-44, height-29, f"{doc.page:02}")
        c.setFillColor(rgb(TEAL))
        c.rect(44, 34, content, 1.3, stroke=0, fill=1)
        c.drawString(44, 19, shorten(report.subtitle, 130))
    doc = SimpleDocTemplate(str(path), title=report.title, author="Polystat", pagesize=(width, height),
                            leftMargin=38, rightMargin=38, topMargin=60, bottomMargin=45)
    story = []
    for i, page in enumerate(track(report.pages, "PDF"), 1):
        if i > 1:
            story.append(PageBreak())
        story.extend([para(f"SECTION   {i:02}", 9, TEAL, True), Spacer(1, 4),
                      para(page.title, 24, NAVY, True), Spacer(1, 8), para(page.narrative), Spacer(1, 12)])
        if page.facts:
            for j in range(0, len(page.facts), 4):
                cells = [[para(k, 9), Spacer(1, 4), para(_number(v), 14, TEAL, True)]
                         for k, v in list(page.facts.items())[j:j+4]]
                table = Table([cells], colWidths=[content/len(cells)]*len(cells))
                table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), rgb(PALE)),
                    ("INNERGRID", (0,0), (-1,-1), 3, colors.white), ("VALIGN", (0,0), (-1,-1), "TOP"),
                    ("TOPPADDING", (0,0), (-1,-1), 8), ("BOTTOMPADDING", (0,0), (-1,-1), 8)]))
                story.extend([table, Spacer(1, 12)])
        headers, rows = _excerpt(page, 10)
        if headers:
            grid = [[para(h, 9, WHITE, True) for h in headers]] + [[para(c, 9) for c in row] for row in rows]
            table = Table(grid, colWidths=[content/len(headers)]*len(headers), repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), rgb(NAVY)),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [rgb(PALE), colors.white]),
                ("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("TOPPADDING", (0,0), (-1,-1), 6),
                ("BOTTOMPADDING", (0,0), (-1,-1), 6)]))
            story.extend([table, Spacer(1, 10), para(_note(page, len(rows)), 8, TEAL)])
    doc.build(story, onFirstPage=frame, onLaterPages=frame)


def _slides(report, path):
    """Render the risk report as editable PowerPoint slides containing highlights and compact tables.

    Parameters
    ----------
    report : RiskReport
        Prepared sections to render in document order.
    path : str or Path
        Local file location, resolved from the working directory when relative.
    """
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    def box(x, y, w, h, text, size, color=INK, bg=WHITE, bold=False):
        """Position a styled editable text box using slide coordinates and the supplied foreground
        and background colors.

        Parameters
        ----------
        x : float
            Box position or extent in the coordinate system of the slide.
        y : float
            Box position or extent in the coordinate system of the slide.
        w : float
            Box position or extent in the coordinate system of the slide.
        h : float
            Box position or extent in the coordinate system of the slide.
        text : str
            Text content to typeset.
        size : float
            Font size in points.
        color : str, default=INK
            Foreground or background color used by the renderer.
        bg : str, default=WHITE
            Foreground or background color used by the renderer.
        bold : bool, default=False
            Use a bold font for emphasis.
        """
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(bg)
        shape.line.fill.background()
        frame = shape.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = frame.paragraphs[0]
        p.text = text
        p.font.name, p.font.size, p.font.bold = "Calibri", Pt(size), bold
        p.font.color.rgb = RGBColor.from_string(color)
    for i, page in enumerate(track(report.pages, "Présentation"), 1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box(0, 0, 13.333, .48, f"   POLYSTAT      /      {i:02}      /      {shorten(report.title, 75)}", 12, WHITE, NAVY, True)
        box(.45, .6, 12.4, .57, shorten(page.title, 58), 30, NAVY, bold=True)
        box(.45, 1.19, 12.4, .77, shorten(page.narrative, 235), 14)
        top = 2.1
        if page.facts:
            facts = list(page.facts.items())[:4]
            w = 12.35/len(facts)
            for j, (k, v) in enumerate(facts):
                box(.5+j*w, top, w-.09, .36, shorten(k, 26), 11, NAVY, PALE)
                box(.5+j*w, top+.36, w-.09, .46, _number(v)[:23], 16, TEAL, PALE, True)
            top += .99
        headers, rows = _excerpt(page, 6 if page.facts else 8)
        if headers:
            table = slide.shapes.add_table(len(rows)+1, len(headers), Inches(.5), Inches(top),
                                           Inches(12.25), Inches(.5*(1+len(rows)))).table
            for j, row in enumerate([headers]+rows):
                for k, text in enumerate(row):
                    cell = table.cell(j, k)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if not j else PALE if j%2 else WHITE)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = cell.text_frame.paragraphs[0]
                    p.text = shorten(text, width=max(16, 158//len(headers)), placeholder="…")
                    p.font.name, p.font.size, p.font.bold = "Calibri", Pt(12), not j
                    p.font.color.rgb = RGBColor.from_string(WHITE if not j else INK)
        box(.45, 6.9, 12.4, .35, _note(page, len(rows)), 10, TEAL)
    prs.save(path)


writers = {".xlsx": _excel, ".docx": _word, ".pdf": _pdf, ".pptx": _slides}
