"""
Task 3 — Convert toàn bộ file trong data/landing/ thành Markdown.

Sử dụng MarkItDown của Microsoft:
    https://github.com/microsoft/markitdown

Cài đặt:
    pip install markitdown

Hướng dẫn:
    1. Scan toàn bộ file trong data/landing/ (PDF, DOCX, JSON)
    2. Convert sang Markdown
    3. Lưu vào data/standardized/ giữ nguyên cấu trúc thư mục
"""

import json
import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

try:
    from markitdown import MarkItDown
except ImportError:  # MarkItDown is optional; DOCX fallback below keeps the task runnable.
    MarkItDown = None

LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _docx_to_markdown(filepath: Path) -> str:
    """Extract readable paragraphs from a DOCX without external packages."""
    with ZipFile(filepath) as docx:
        xml_bytes = docx.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []

    for paragraph in root.findall(".//w:p", ns):
        parts = [node.text for node in paragraph.findall(".//w:t", ns) if node.text]
        text = _clean_text(" ".join(parts))
        if not text:
            continue

        if text.isupper() and len(text) <= 120:
            paragraphs.append(f"## {text.title()}")
        elif re.match(r"^(Chương|Điều|Mục)\s+\w+", text, flags=re.IGNORECASE):
            paragraphs.append(f"### {text}")
        else:
            paragraphs.append(text)

    title = filepath.stem.replace("_", " ")
    return _clean_text(f"# {title}\n\n" + "\n\n".join(paragraphs))


def _convert_file_to_markdown(filepath: Path) -> str:
    if MarkItDown is not None:
        md = MarkItDown()
        result = md.convert(str(filepath))
        if getattr(result, "text_content", ""):
            return result.text_content

    if filepath.suffix.lower() == ".docx":
        return _docx_to_markdown(filepath)

    raise RuntimeError(
        f"Cannot convert {filepath.name}. Install markitdown for {filepath.suffix} files."
    )


def convert_legal_docs():
    """Convert PDF/DOCX files trong data/landing/legal/ sang markdown."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filepath in legal_dir.iterdir():
        if filepath.suffix.lower() in (".pdf", ".docx", ".doc"):
            print(f"Converting: {filepath.name}")
            try:
                content = _convert_file_to_markdown(filepath)
            except RuntimeError as exc:
                print(f"  ⚠ Skipped: {exc}")
                continue

            header = (
                f"# {filepath.stem}\n\n"
                f"**Source file:** {escape(filepath.name)}\n"
                f"**Document type:** legal\n\n---\n\n"
            )
            output_path = output_dir / f"{filepath.stem}.md"
            output_path.write_text(header + _clean_text(content), encoding="utf-8")
            print(f"  ✓ Saved: {output_path}")


def convert_news_articles():
    """Convert JSON crawled articles trong data/landing/news/ sang markdown."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filepath in news_dir.iterdir():
        if filepath.suffix.lower() == ".json":
            print(f"Converting: {filepath.name}")
            data = json.loads(filepath.read_text(encoding="utf-8"))
            output_path = output_dir / f"{filepath.stem}.md"

            header = f"# {data.get('title', 'Unknown')}\n\n"
            header += f"**Source:** {data.get('url', 'N/A')}\n"
            header += f"**Published:** {data.get('published_at', 'N/A')}\n"
            header += f"**Crawled:** {data.get('date_crawled', 'N/A')}\n"
            header += "**Document type:** news\n\n---\n\n"

            content = header + data.get("content_markdown", "")
            output_path.write_text(_clean_text(content), encoding="utf-8")
            print(f"  ✓ Saved: {output_path}")


def convert_all():
    """Convert toàn bộ files."""
    print("=" * 50)
    print("Task 3: Convert to Markdown (MarkItDown)")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    convert_legal_docs()

    print("\n--- News Articles ---")
    convert_news_articles()

    print("\n✓ Done! Output tại:", OUTPUT_DIR)


if __name__ == "__main__":
    convert_all()
