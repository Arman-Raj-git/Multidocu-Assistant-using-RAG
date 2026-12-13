"""Reading uploaded files and splitting them into chunks."""
import csv
import io
import json
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, List, Optional
from xml.etree import ElementTree

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pypdf import PdfReader

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".webp": "image/webp", ".heic": "image/heic", ".heif": "image/heif"}
MAX_ZIP_FILES = 100
MAX_ZIP_BYTES = 50 * 1024 * 1024  # total size after unzipping

ImageReader = Callable[[bytes, str], str]


def _doc(text: str, source: str, **extra) -> Document:
    return Document(page_content=text, metadata={"source": source, **extra})


def read_pdf(name: str, data: bytes) -> List[Document]:
    return [_doc(page.extract_text() or "", name, page=number)
            for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1)]


def read_docx(name: str, data: bytes) -> List[Document]:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    text = "\n".join("".join(t.text or "" for t in p.iter(f"{w}t"))
                     for p in root.iter(f"{w}p"))
    return [_doc(text, name)]


def read_pptx(name: str, data: bytes) -> List[Document]:
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    docs = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        slides = [n for n in archive.namelist()
                  if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
        slides.sort(key=lambda n: int(n.rsplit("slide", 1)[1][:-4]))
        for number, slide in enumerate(slides, 1):
            root = ElementTree.fromstring(archive.read(slide))
            text = "\n".join(t.text or "" for t in root.iter(f"{a}t"))
            docs.append(_doc(text, name, slide=number))
    return docs


def read_xlsx(name: str, data: bytes) -> List[Document]:
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    docs = []
    for sheet in book.worksheets:
        header = None
        for number, row in enumerate(sheet.iter_rows(values_only=True), 1):
            if all(value is None for value in row):
                continue
            if header is None:  # first non-empty row holds the column names
                header = ["" if v is None else str(v) for v in row]
                continue
            text = "\n".join(f"{k}: {v}" for k, v in zip(header, row) if v is not None)
            docs.append(_doc(text, name, sheet=sheet.title, row=number))
    book.close()
    return docs


def read_csv(name: str, data: bytes) -> List[Document]:
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    return [_doc("\n".join(f"{k}: {v}" for k, v in row.items()), name, row=number)
            for number, row in enumerate(rows, 1)]


def read_json(name: str, data: bytes) -> List[Document]:
    content = json.loads(data.decode("utf-8-sig"))
    return [_doc(json.dumps(content, indent=2, ensure_ascii=False), name)]


class _TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style") and self.skip > 0

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def read_html(name: str, data: bytes) -> List[Document]:
    parser = _TextOnly()
    parser.feed(data.decode("utf-8-sig", errors="replace"))
    return [_doc("\n".join(parser.parts), name)]


def read_text(name: str, data: bytes) -> List[Document]:
    """Fallback for .txt, .md, source code and any other plain-text file."""
    if b"\x00" in data[:4096]:
        raise ValueError("this file type is not supported")
    try:
        return [_doc(data.decode("utf-8-sig"), name)]
    except UnicodeDecodeError:
        raise ValueError("this file type is not supported") from None


READERS = {".pdf": read_pdf, ".docx": read_docx, ".pptx": read_pptx,
           ".xlsx": read_xlsx, ".xlsm": read_xlsx, ".csv": read_csv,
           ".json": read_json, ".html": read_html, ".htm": read_html}


def read_zip(name: str, data: bytes, describe_image: Optional[ImageReader],
             skipped: List[str]) -> List[Document]:
    """Read every file inside a ZIP, in memory (nothing is written to disk)."""
    docs = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.infolist()
                   if not m.is_dir() and not m.filename.startswith("__MACOSX")
                   and not Path(m.filename).name.startswith(".")]
        if len(members) > MAX_ZIP_FILES:
            raise ValueError(f"ZIP has more than {MAX_ZIP_FILES} files")
        if sum(m.file_size for m in members) > MAX_ZIP_BYTES:
            raise ValueError("ZIP is too large when unzipped (limit 50 MB)")
        for member in members:
            inner = f"{name}/{member.filename}"
            if member.filename.lower().endswith(".zip"):
                skipped.append(f"{inner}: ZIP inside a ZIP is not opened")
                continue
            try:
                docs += load_document(inner, archive.read(member), describe_image, skipped)
            except Exception as error:  # one bad file must not stop the rest
                skipped.append(f"{inner}: {error}")
    return docs


def load_document(name: str, data: bytes, describe_image: Optional[ImageReader] = None,
                  skipped: Optional[List[str]] = None) -> List[Document]:
    """Turn one uploaded file into a list of Documents."""
    extension = Path(name).suffix.lower()
    if extension == ".zip":
        docs = read_zip(name, data, describe_image, [] if skipped is None else skipped)
    elif extension in IMAGE_TYPES:
        if describe_image is None:
            raise ValueError("no image reader available")
        docs = [_doc(describe_image(data, IMAGE_TYPES[extension]), name)]
    else:
        docs = READERS.get(extension, read_text)(name, data)

    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise ValueError("no readable text found (scanned PDFs need OCR)")
    return docs


def chunk_documents(documents: List[Document], chunk_size: int,
                    chunk_overlap: int) -> List[Document]:
    """Split long documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)
