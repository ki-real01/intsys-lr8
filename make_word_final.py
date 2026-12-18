"""Новый Word-отчёт из Markdown и PNG, с сохранением титульника прошлой работы."""
import argparse
import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import Cm, Pt, RGBColor
from PIL import Image


def plain(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "").replace("`", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", required=True, type=int, choices=[7, 8])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    lab = root / f"Лаба {args.lab}"
    report = lab / "report" / "REPORT.md"
    if not report.exists():
        raise SystemExit("Нет отчёта по завершённым измерениям")
    target = args.output or root / "Отчеты_word" / f"Лаба_{args.lab}_отчет.docx"
    if target.exists():
        raise SystemExit("Word-файл уже существует; без согласования не перезаписан")
    document = Document(root / "Отчеты_word" / "Лаба_6_отчет.docx")
    body = document.element.body
    cut = False
    for element in list(body):
        txt = "".join(t.text or "" for t in element.iter() if t.tag.endswith("}t"))
        if txt.strip() == "Введение":
            cut = True
        if cut and not element.tag.endswith("}sectPr"):
            body.remove(element)
    if not cut:
        raise SystemExit("Не найден конец титульного листа; шаблон оставлен без изменений")
    topic = "Наблюдаемость и регрессия" if args.lab == 7 else "Безопасность агента"
    for element in body.iter():
        if element.tag.endswith("}t") and element.text:
            element.text = (element.text.replace("ЛАБОРАТОРНОЙ РАБОТЕ 6", f"ЛАБОРАТОРНОЙ РАБОТЕ {args.lab}")
                            .replace("Мультиагентная система", topic)
                            .replace("13.12.2026", date.today().strftime("%d.%m.%Y")))
    # Не менять Normal: его пустые абзацы задают геометрию титульного листа.
    body_style = document.styles.add_style("ОсновнойЛР", WD_STYLE_TYPE.PARAGRAPH)
    body_style.base_style = document.styles["Normal"]
    body_style.font.name = "Times New Roman"
    body_style.font.size = Pt(12)
    body_style.paragraph_format.line_spacing = 1.5
    body_style.paragraph_format.space_after = Pt(4)
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        style = document.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.5
        if name != "Normal":
            style.font.bold = True
            style.paragraph_format.keep_with_next = True
    lines = report.read_text(encoding="utf-8").splitlines()
    i, tables, figures = 0, 0, 0
    pending_caption = None
    first_heading = True
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("Таблица ") and " — " in line:
            pending_caption = line
            i += 1
            continue
        if line.startswith("# "):
            i += 1
            continue
        if line.startswith("## "):
            title = plain(line[3:])
            heading = document.add_heading(title, 1)
            if first_heading or title == "Источники":
                heading.paragraph_format.page_break_before = True
            first_heading = False
            i += 1
            continue
        if line.startswith("### "):
            document.add_heading(plain(line[4:]), 2)
            i += 1
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
        if image_match:
            title, relative = image_match.groups()
            picture = lab / "report" / relative
            if not picture.is_file():
                raise SystemExit(f"Нет рисунка: {picture}")
            figures += 1
            p = document.add_paragraph(style=body_style)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            with Image.open(picture) as img:
                w, h = img.size
            width = min(16, 20 * w / h)  # читаемая матрица остаётся не выше 20 см
            p.add_run().add_picture(str(picture), width=Cm(width))
            caption = document.add_paragraph(f"Рисунок {figures} — {plain(title)}", style=body_style)
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [plain(x.strip()) for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", x.replace(" ", "")) for x in row):
                    block.append(row)
                i += 1
            tables += 1
            caption = document.add_paragraph(pending_caption or f"Таблица {tables} — Данные эксперимента", style=body_style)
            pending_caption = None
            caption.paragraph_format.keep_with_next = True
            table = document.add_table(rows=0, cols=len(block[0]))
            table.style = "Table Grid"
            for number, row in enumerate(block):
                cells = table.add_row().cells
                from docx.oxml import OxmlElement
                table.rows[-1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                for j, value in enumerate(row):
                    cells[j].text = value
                    for p in cells[j].paragraphs:
                        p.paragraph_format.line_spacing = 1
                        p.paragraph_format.space_after = Pt(2)
                        for run in p.runs:
                            run.font.name = "Times New Roman"
                            run.font.size = Pt(10)
                            run.bold = number == 0
                if number == 0:
                    from docx.oxml import OxmlElement
                    repeat_header = OxmlElement("w:tblHeader")
                    table.rows[0]._tr.get_or_add_trPr().append(repeat_header)
            document.add_paragraph()
            continue
        document.add_paragraph(plain(line), style=body_style)
        i += 1
    document.save(target)
    print(target)
    print("Таблиц:", tables, "рисунков:", figures)


if __name__ == "__main__":
    main()
