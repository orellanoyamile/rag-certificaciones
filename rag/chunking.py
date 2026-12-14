"""Chunking estructural jerárquico ("structure-aware, parent-child chunking").

Por qué esta estrategia para guías de certificación
----------------------------------------------------
Las guías de examen son documentos *semi-estructurados*: secciones -> dominios -> enunciados de
tarea (1.1, 1.2, ...) -> viñetas de dos niveles, más alguna tabla. Un chunking de tamaño fijo
(p. ej. 500 tokens con overlap) corta listas a la mitad, mezcla dominios distintos en un mismo
chunk y separa una viñeta de su enunciado, lo que degrada tanto BM25 como la búsqueda semántica.

Reglas:
  1. Unidad natural = sección hoja de la jerarquía (enunciado de tarea, subsección).
  2. Cada chunk lleva un *contextual header* con el breadcrumb completo
     ("Guía MLS-C01 > Contenido del examen > Dominio 3: modelado > 3.4 ...") que se indexa
     junto al texto: así "hiperparámetros del dominio de modelado" matchea aunque la palabra
     "modelado" sólo aparezca en el título del dominio.
  3. Listas íntegras: sólo se parte por límites de viñeta/párrafo; si una sección supera
     `chunk_max_words`, la continuación repite la frase introductoria de la lista (overlap
     semántico) en lugar de un overlap ciego de N tokens.
  4. Tablas = chunks atómicos, en Markdown + oraciones en lenguaje natural por fila.
  5. Secciones muy cortas (< `chunk_min_words`) se fusionan con la siguiente hermana (mismo padre).
  6. Parent-child: cada chunk apunta a su sección padre (nivel 2, p. ej. el Dominio). En
     recuperación, si varios hijos del mismo padre aparecen en el top-k, se expande al padre
     ("small-to-big"): precisión al buscar, contexto completo al generar.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

from .config import settings
from .pdf_parser import Element, ParsedDocument


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str  # contenido en Markdown (lo que ve el LLM)
    breadcrumb: str
    section_path: list[str]
    pages: list[int]
    kind: str  # text | table
    parent_id: str | None
    words: int
    content_hash: str
    metadata: dict = field(default_factory=dict)

    @property
    def index_text(self) -> str:
        """Texto que se indexa (BM25 + embeddings): contextual header + contenido."""
        return f"{self.breadcrumb}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Section:
    path: list[str]
    level: int
    items: list[Element] = field(default_factory=list)


def _words(text: str) -> int:
    return len(text.split())


def _render(el: Element) -> str:
    if el.kind == "bullet":
        return ("  " * (el.level - 1)) + f"- {el.text}"
    if el.kind == "table":
        return el.text + "\n\n" + "\n".join(el.meta.get("sentences", []))
    return el.text


def _sections(doc: ParsedDocument) -> list[_Section]:
    stack: list[tuple[int, str]] = []
    sections: list[_Section] = [_Section(path=[], level=0)]
    for el in doc.elements:
        if el.kind == "heading":
            while stack and stack[-1][0] >= el.level:
                stack.pop()
            stack.append((el.level, el.text))
            sections.append(_Section(path=[t for _, t in stack], level=el.level))
        else:
            sections[-1].items.append(el)
    return [s for s in sections if s.items]


def _split_items(items: list[Element], max_words: int) -> list[list[Element]]:
    """Agrupa elementos respetando límites de viñeta; nunca parte una tabla ni un ítem."""
    groups: list[list[Element]] = []
    current: list[Element] = []
    lead_in: Element | None = None  # última frase introductoria ("...los siguientes:")
    for el in items:
        if el.kind == "table":
            if current:
                groups.append(current)
            groups.append([el])
            current = []
            continue
        size = sum(_words(_render(e)) for e in current)
        if current and size + _words(_render(el)) > max_words:
            groups.append(current)
            # Overlap semántico: la continuación de una lista repite su frase introductoria.
            current = [lead_in] if (lead_in and el.kind == "bullet" and settings.chunk_overlap_items) else []
        if el.kind == "paragraph":
            lead_in = el if el.text.rstrip().endswith(":") else None
        current.append(el)
    if current:
        groups.append(current)
    return groups


def chunk_document(doc: ParsedDocument, doc_id: str, extra_metadata: dict | None = None) -> tuple[list[Chunk], dict[str, dict]]:
    """Devuelve (chunks hijos, secciones padre) listos para indexar."""
    title = doc.title
    raw: list[tuple[_Section, list[Element]]] = []
    for sec in _sections(doc):
        for group in _split_items(sec.items, settings.chunk_max_words):
            raw.append((sec, group))

    # Fusión de fragmentos muy cortos con la siguiente sección hermana (mismo padre).
    merged: list[tuple[_Section, list[Element]]] = []
    carry: tuple[_Section, list[Element]] | None = None
    for sec, group in raw:
        if carry is not None:
            csec, cgroup = carry
            if csec.path[:-1] == sec.path[:-1] and group[0].kind != "table":
                # El fragmento corto se antepone con su propio título para no perder contexto.
                heading = Element("paragraph", f"**{csec.path[-1]}**", cgroup[0].page) if csec.path else None
                group = ([heading] if heading else []) + cgroup + group
                carry = None
            else:
                merged.append(carry)
                carry = None
        words = sum(_words(_render(e)) for e in group)
        if words < settings.chunk_min_words and group[0].kind != "table":
            carry = (sec, group)
            continue
        merged.append((sec, group))
    if carry:
        merged.append(carry)

    chunks: list[Chunk] = []
    parents: dict[str, dict] = {}
    for i, (sec, group) in enumerate(merged):
        path = sec.path or ["General"]
        parent_path = path[:2] if len(path) >= 2 else path[:1]
        parent_id = f"{doc_id}::p::" + hashlib.md5(" > ".join(parent_path).encode()).hexdigest()[:8]
        text = "\n".join(_render(e) for e in group).strip()
        breadcrumb = " > ".join([title] + path)
        pages = sorted({e.page for e in group})
        chunk = Chunk(
            id=f"{doc_id}::{i:03d}",
            doc_id=doc_id,
            text=text,
            breadcrumb=breadcrumb,
            section_path=path,
            pages=pages,
            kind="table" if group[0].kind == "table" else "text",
            parent_id=parent_id,
            words=_words(text),
            content_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
            metadata={"doc_title": title, **(extra_metadata or {})},
        )
        chunks.append(chunk)
        p = parents.setdefault(
            parent_id,
            {"id": parent_id, "breadcrumb": " > ".join([title] + parent_path), "children": [], "pages": set()},
        )
        p["children"].append(chunk.id)
        p["pages"].update(pages)

    by_id = {c.id: c for c in chunks}
    for p in parents.values():
        p["pages"] = sorted(p["pages"])
        parts = []
        for cid in p["children"]:
            c = by_id[cid]
            sub = c.section_path[len(p["breadcrumb"].split(" > ")) - 1 :]
            header = f"### {' > '.join(sub)}\n" if sub else ""
            parts.append(header + c.text)
        p["text"] = "\n\n".join(parts)
        p["words"] = _words(p["text"])
    return chunks, parents


def describe(chunks: list[Chunk]) -> str:
    sizes = [c.words for c in chunks]
    return (
        f"{len(chunks)} chunks | palabras min/med/max = {min(sizes)}/{sorted(sizes)[len(sizes)//2]}/{max(sizes)}"
        f" | tablas = {sum(c.kind == 'table' for c in chunks)}"
    )


_SLUG = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    return _SLUG.sub("-", name.lower()).strip("-")
