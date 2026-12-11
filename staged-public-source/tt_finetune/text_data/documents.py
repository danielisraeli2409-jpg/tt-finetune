"""Optional CPU extraction; no OCR, remote fetch or model execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from pathlib import Path
import unicodedata

from .core import DataError, file_digest, identity, optional
from .sources import TextDataset


@dataclass(frozen=True)
class Document:
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def clean_text(text, *, unicode_form="NFC", strip_controls=True, collapse_spaces=False):
    if unicode_form not in {"NFC", "NFKC", "NFD", "NFKD", None}:
        raise DataError("Invalid Unicode normalization")
    if unicode_form:
        text = unicodedata.normalize(unicode_form, text)
    if strip_controls:
        text = "".join(
            c
            for c in text
            if c in "\n\r\t" or not unicodedata.category(c).startswith("C")
        )
    if collapse_spaces:
        text = re.sub(r"[^\S\n]+", " ", text)
    return text.strip()


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden, self.parts = 0, []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if not self.hidden and tag in {"p", "div", "br", "h1", "h2", "h3", "li", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"}:
            self.hidden = max(0, self.hidden - 1)
        if not self.hidden and tag in {"p", "div", "h1", "h2", "h3", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def extract_documents(path, *, max_file_bytes=64 * 1024**2, cleaning=None):
    path = Path(path).expanduser().resolve()
    if path.stat().st_size > max_file_bytes:
        raise DataError(
            f"Document exceeds {max_file_bytes} byte extraction limit: {path}"
        )
    source, suffix = str(path), path.suffix.lower()
    base = {"sha256": file_digest(path), "extractor": "tt-text-data-v1", "ocr": False}

    def document(text, **metadata):
        text = clean_text(text, **(cleaning or {}))
        if not text:
            raise DataError(
                f"No accessible text extracted from {path}; OCR is not performed"
            )
        return Document(text, source, {**base, **metadata})

    if suffix in {".txt", ".md", ".markdown", ".text"}:
        yield document(path.read_text(encoding="utf-8"))
    elif suffix in {".html", ".htm"}:
        parser = _HTMLText()
        parser.feed(path.read_text(encoding="utf-8"))
        yield document(
            "".join(parser.parts),
            limitation="HTML source text only; no JavaScript/CSS rendering",
        )
    elif suffix == ".pdf":
        pdf = optional("pypdf", "documents")
        reader = pdf.PdfReader(path)
        if reader.is_encrypted:
            raise DataError("Encrypted PDF requires user decryption before extraction")
        for page, value in enumerate(reader.pages, 1):
            yield document(
                value.extract_text() or "",
                page=page,
                limitation="PDF reading order/layout may differ; no OCR or image extraction",
            )
    elif suffix == ".docx":
        docx = optional("docx", "documents")
        doc = docx.Document(path)
        # Iterate XML block order, preserving paragraph/table ordering.
        for index, block in enumerate(doc.element.body):
            tag = block.tag.rsplit("}", 1)[-1]
            if tag == "p":
                from docx.text.paragraph import Paragraph

                text = Paragraph(block, doc).text
            elif tag == "tbl":
                from docx.table import Table

                text = "\n".join(
                    " | ".join(c.text for c in row.cells)
                    for row in Table(block, doc).rows
                )
            else:
                continue
            if text.strip():
                yield document(
                    text,
                    block=index,
                    limitation="Main body text/tables; no comments, drawing text or tracked-change reconstruction",
                )
    elif suffix in {".csv", ".tsv"}:
        from .sources import load_dataset

        for index, row in enumerate(load_dataset(path)):
            text = "\n".join(
                f"{key}: {value}"
                for key, value in row.items()
                if not key.startswith("_")
            )
            yield document(text, row=index)
    elif suffix in {".xlsx", ".xlsm"}:
        xlsx = optional("openpyxl", "documents")
        workbook = xlsx.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in workbook:
                rows = sheet.iter_rows(values_only=True)
                headers = next(rows, None)
                if headers is None:
                    continue
                for i, row in enumerate(rows, 2):
                    text = "\n".join(
                        f"{header}: {value}" for header, value in zip(headers, row)
                    )
                    yield document(
                        text,
                        sheet=sheet.title,
                        row=i,
                        limitation="Cached cell values only; formulas are not evaluated",
                    )
        finally:
            workbook.close()
    else:
        raise DataError(f"Unsupported document suffix {suffix}")


def chunk_document(document, *, max_chars=4000, overlap_chars=0):
    """Paragraph/heading-aware chunks with exact source character spans."""
    if not 0 <= overlap_chars < max_chars or max_chars < 16:
        raise DataError("Invalid chunk size/overlap")
    text = document.text
    heading, start, index = None, 0, 0
    boundaries = [match.end() for match in re.finditer(r"\n\s*\n|\n(?=#{1,6} )", text)]
    while start < len(text):
        end = min(len(text), start + max_chars)
        choices = [b for b in boundaries if start + max_chars // 3 <= b <= end]
        if choices and end < len(text):
            end = choices[-1]
        chunk = text[start:end]
        found = re.findall(r"(?m)^#{1,6}\s+(.+)$", chunk)
        if found:
            heading = found[-1]
        yield {
            "text": chunk,
            "document_id": document.metadata.get("sha256", identity(text)),
            "_provenance": {
                "source": document.source,
                "document_sha256": document.metadata.get("sha256", identity(text)),
                "chunk": index,
                "char_start": start,
                "char_end": end,
                "heading": heading,
                **document.metadata,
            },
        }
        index += 1
        if end == len(text):
            break
        start = max(start + 1, end - overlap_chars)


def documents_dataset(
    paths, *, chunking=None, cleaning=None, max_file_bytes=64 * 1024**2
):
    paths = tuple(Path(p).expanduser().resolve() for p in paths)

    def generate():
        for path in paths:
            for document in extract_documents(
                path, cleaning=cleaning, max_file_bytes=max_file_bytes
            ):
                yield from chunk_document(document, **(chunking or {}))

    return TextDataset(
        generate,
        lambda: {
            "documents": [(str(p), file_digest(p)) for p in paths],
            "chunking": chunking,
            "cleaning": cleaning,
            "max_file_bytes": max_file_bytes,
        },
    )
