import pytest

from app.processing.markdown_processor import process_markdown


def test_preserves_heading_hierarchy():
    markdown = "# Main Heading\n\n## Subheading\n\n### Section"

    result = process_markdown(markdown)

    assert result == markdown


def test_preserves_numbered_lists():
    markdown = "1. First item\n2. Second item"

    result = process_markdown(markdown)

    assert result == markdown


def test_preserves_bulleted_lists():
    markdown = "- First item\n- Second item"

    result = process_markdown(markdown)

    assert result == markdown


def test_preserves_markdown_tables():
    markdown = "| Name | Amount |\n|---|---:|\n| Item A | 100 |"

    result = process_markdown(markdown)

    assert result == markdown


def test_preserves_image_placeholders():
    markdown = "<!-- image -->"

    result = process_markdown(markdown)

    assert result == markdown


def test_removes_internal_page_markers():
    markdown = "# Page One\n\n<!-- PAGE 1 -->\n\nPage content."

    result = process_markdown(markdown)

    assert "<!-- PAGE 1 -->" not in result
    assert "# Page One" in result
    assert "Page content." in result


def test_preserves_multilingual_text():
    markdown = "# 中文标题\n\nनमस्ते दुनिया\n\nမြန်မာစာ"

    result = process_markdown(markdown)

    assert result == markdown


def test_normalizes_line_endings():
    markdown = "# Heading\r\n\r\nParagraph."

    result = process_markdown(markdown)

    assert result == "# Heading\n\nParagraph."


def test_removes_excessive_blank_lines():
    markdown = "# Heading\n\n\n\nParagraph."

    result = process_markdown(markdown)

    assert result == "# Heading\n\nParagraph."


def test_decodes_html_entities():
    markdown = "A &amp; B"

    result = process_markdown(markdown)

    assert result == "A & B"


def test_returns_empty_string_for_empty_input():
    assert process_markdown("") == ""
