import re
import html


def _normalize_line_endings(markdown: str) -> str:
    return markdown.replace("\r\n", "\n").replace("\r", "\n")


def _remove_page_markers(markdown: str) -> str:
    """Remove internal page markers from the final Markdown."""
    return re.sub(
        r"<!--\s*PAGE\s+\d+\s*-->\s*",
        "",
        markdown,
        flags=re.IGNORECASE
    )


def process_markdown(markdown: str) -> str:
    """
    Clean extracted Markdown while preserving its original structure.

    Preserves:
    - Heading hierarchy
    - Numbered and bulleted lists
    - Markdown tables
    - Image placeholders
    - Special characters
    - Multilingual text
    """

    if not markdown:
        return ""

    markdown = _normalize_line_endings(markdown)

    markdown = html.unescape(markdown)

    markdown = _remove_page_markers(markdown)

    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    return markdown.strip()
