"""Parser de PDF *layout-aware* con PyMuPDF.

En lugar de extraer texto plano (que pierde la jerarquía), leemos cada línea con su tipografía
(tamaño, negrita, fuente, sangría) y la convertimos en elementos estructurales:

    heading(level 1..3) | paragraph | bullet(level 1..2) | table

Reglas derivadas de la guía de examen (y genéricas para documentos del mismo template):
  * 20 pt                      -> heading nivel 1 ("Introducción", "Contenido del examen", "Apéndice")
  * >= 11.5 pt en negrita      -> heading nivel 2 ("Dominio 1: ingeniería de datos", "Resultados del examen")
  * 10 pt negrita en margen    -> heading nivel 3 ("¿Qué se considera fuera del alcance...?")
  * "1.2 Identificar ..."      -> heading nivel 3 (enunciado de tarea del dominio)
  * glifo "•" / "o"            -> viñeta nivel 1 / 2 (el texto llega en la línea siguiente)
  * tablas (find_tables)       -> elemento atómico (no se parte nunca)
  * <= 8.5 pt o "N | PÁGINA"   -> ruido de encabezado/pie: se descarta
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

TASK_RE = re.compile(r"^\d+\.\d+\s+\S")
FOOTER_RE = re.compile(r"^\d+\s*\|\s*P[ÁA]GINA$", re.IGNORECASE)
BULLET_GLYPHS = {"•": 1, "o": 2, "▪": 2, "◦": 2, "-": 1}


@dataclass
class Element:
    kind: str  # heading | paragraph | bullet | table
    text: str
    page: int
    level: int = 0
    x: float = 0.0
    meta: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    title: str
    source: str
    pages: int
    elements: list[Element]


def _inside(bbox, rects) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(r.x0 - 2 <= cx <= r.x1 + 2 and r.y0 - 2 <= cy <= r.y1 + 2 for r in rects)


def _table_to_element(table, page_no: int) -> Element | None:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in table.extract()]
    rows = [r for r in rows if any(r)]
    # PyMuPDF devuelve celdas vacías desalineadas por celdas combinadas: compactamos cada fila.
    rows = [[c for c in r if c] for r in rows]
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in body]
    # Versión en lenguaje natural: mejora el match léxico/semántico de preguntas como
    # "¿cuánto pesa el dominio de modelado?" contra filas de una tabla.
    sentences = [
        "; ".join([f"{header[0]}: {r[0]}"] + [f"{h}: {c}" for h, c in zip(header[1:], r[1:])]) + "."
        for r in body
        if r
    ]
    return Element(
        kind="table",
        text="\n".join(md),
        page=page_no,
        meta={"sentences": sentences, "header": header, "rows": body},
    )


def parse_pdf(path: str | Path) -> ParsedDocument:
    import pymupdf

    path = Path(path)
    doc = pymupdf.open(path)
    elements: list[Element] = []
    title_parts: list[str] = []

    for pno, page in enumerate(doc, start=1):
        tables = []
        try:
            tables = list(page.find_tables().tables)
        except Exception:  # pragma: no cover - PDFs sin tablas detectables
            tables = []
        table_rects = [pymupdf.Rect(t.bbox) for t in tables]
        page_items: list[tuple[float, Element]] = []
        for t in tables:
            el = _table_to_element(t, pno)
            if el:
                page_items.append((t.bbox[1], el))

        pending_bullet: int | None = None
        current: Element | None = None
        last_y1 = 0.0

        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join("".join(s["text"] for s in line["spans"]).split())
                first = spans[0]
                size, bold = first["size"], bool(first["flags"] & 16) or "Bold" in first["font"]
                x0, y0, _, y1 = line["bbox"]

                # 1) Ruido: encabezado/pie de página y celdas de tabla (ya capturadas).
                if size <= 8.5 or FOOTER_RE.match(text) or _inside(line["bbox"], table_rects):
                    continue
                # 2) Portada: título del documento (14 pt en la banda superior de la página 1).
                if pno == 1 and 13 <= size < 19 and y0 < 200:
                    title_parts.append(text)
                    continue
                # 3) Glifo de viñeta: el texto del ítem viene en la próxima línea.
                if text in BULLET_GLYPHS and ("Symbol" in first["font"] or "Courier" in first["font"] or text == "•"):
                    pending_bullet = BULLET_GLYPHS[text]
                    continue

                gap = y0 - last_y1
                last_y1 = y1

                if pending_bullet is not None:
                    current = Element("bullet", text, pno, level=pending_bullet, x=x0, meta={"size": size, "bold": bold})
                    page_items.append((y0, current))
                    pending_bullet = None
                    continue

                level = 0
                if size >= 19:
                    level = 1
                elif size >= 11.5 and bold:
                    level = 2
                elif (bold and x0 < 80) or TASK_RE.match(text):
                    level = 3
                # 4) Continuación de un ítem/párrafo/título partido en dos líneas
                #    (misma sangría, mismo tamaño de fuente y sin salto vertical grande).
                #    Los títulos admiten sangría francesa (la 2.ª línea de "4.1 ..." está más adentro).
                same_indent = (
                    -3 < x0 - current.x < 25 if current is not None and current.kind == "heading"
                    else current is not None and abs(x0 - current.x) < 3
                )
                if (
                    same_indent
                    and gap < size * 0.9
                    and abs(size - current.meta.get("size", size)) < 0.6
                    and bold == current.meta.get("bold", bold)
                    and not (level and current.kind != "heading")
                    and not TASK_RE.match(text)
                ):
                    current.text = f"{current.text} {text}"
                    continue

                if level:
                    current = Element("heading", text, pno, level=level, x=x0, meta={"size": size, "bold": bold})
                    page_items.append((y0, current))
                    continue

                current = Element("paragraph", text, pno, x=x0, meta={"size": size, "bold": bold})
                page_items.append((y0, current))

        page_items.sort(key=lambda it: it[0])
        elements.extend(el for _, el in page_items)

    title = " — ".join(title_parts) or path.stem
    return ParsedDocument(title=title, source=path.name, pages=len(doc), elements=elements)
