from app.chunking.chunker import split_table


def test_split_table_repeats_real_header(monkeypatch):
    import app.chunking.chunker as chunker

    monkeypatch.setattr(
        chunker,
        "count_tokens",
        lambda text: len(text.splitlines())
    )

    table = """| Name | Description |
|---|---|
| Item 1 | Description 1 |
| Item 2 | Description 2 |
| Item 3 | Description 3 |
| Item 4 | Description 4 |"""

    chunks = split_table(table, max_tokens=4)

    assert len(chunks) > 1

    for chunk in chunks:
        assert "| Name | Description |" in chunk
        assert "|---|---|" in chunk


def test_split_table_does_not_duplicate_headerless_first_row(monkeypatch):
    import app.chunking.chunker as chunker

    monkeypatch.setattr(
        chunker,
        "count_tokens",
        lambda text: len(text.splitlines())
    )

    first_clause = (
        "| Bullet | The Supplier shall modify the Bill of Lading "
        "according to the Buyer's requirements. |"
    )

    table = "\n".join([
        first_clause,
        "|---|---|",
        "| Bullet | Internal approvals have been obtained. |",
        "| Bullet | Payment restrictions apply. |",
        "| Bullet | Export cooperation is required. |",
        "| Bullet | Failure to cooperate constitutes a breach. |",
    ])

    chunks = split_table(table, max_tokens=4)

    assert len(chunks) > 1

    occurrences = sum(
        chunk.count(first_clause)
        for chunk in chunks
    )

    assert occurrences == 1
