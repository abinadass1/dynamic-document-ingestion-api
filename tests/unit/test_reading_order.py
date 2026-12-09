from types import SimpleNamespace

from app.processing.reading_order import correct_reading_order


class ListItem:
    def __init__(self, marker, top, bottom, left=30, right=340, page=3):
        self.marker = marker
        self.enumerated = True
        self.text = f"Paragraph {marker}"
        self.prov = [
            SimpleNamespace(
                page_no=page,
                bbox=SimpleNamespace(
                    l=left,
                    r=right,
                    t=top,
                    b=bottom,
                    coord_origin=SimpleNamespace(value="BOTTOMLEFT"),
                ),
            )
        ]


class TextItem:
    def __init__(self):
        self.enumerated = False
        self.marker = "-"
        self.prov = []


class ChildRef:
    def __init__(self, item):
        self.item = item

    def resolve(self, document):
        return self.item


class ListGroup:
    def __init__(self, items, ref="#/groups/0"):
        self.self_ref = ref
        self.children = [ChildRef(item) for item in items]


class Document:
    def __init__(self, groups):
        self.groups = groups


def make_items(markers):
    """
    Create vertically positioned list items.

    Marker 7 is physically above marker 8,
    regardless of the supplied original order.
    """
    positions = {
        7: (363.9, 258.2),
        8: (261.6, 186.6),
        9: (183.6, 104.2),
        10: (95.2, 35.6),
        11: (95.2, 35.6),
    }

    return [
        ListItem(
            marker=f"{number}.",
            top=positions[number][0],
            bottom=positions[number][1],
        )
        for number in markers
    ]


def test_corrects_reversed_numbered_items():
    items = make_items([8, 7, 9, 10])
    group = ListGroup(items)
    document = Document([group])

    corrections = correct_reading_order(document)

    actual = [
        ref.resolve(document).marker
        for ref in group.children
    ]

    assert actual == ["7.", "8.", "9.", "10."]

    assert len(corrections) == 1
    assert corrections[0]["original_markers"] == [8, 7, 9, 10]
    assert corrections[0]["corrected_markers"] == [7, 8, 9, 10]
    assert corrections[0]["page_number"] == 3


def test_preserves_already_correct_order():
    items = make_items([7, 8, 9, 10])
    group = ListGroup(items)
    document = Document([group])

    original_refs = list(group.children)

    corrections = correct_reading_order(document)

    assert group.children == original_refs
    assert corrections == []


def test_does_not_modify_non_numbered_items():
    items = make_items([7, 8, 9, 10])
    items[0].enumerated = False

    group = ListGroup(items)
    document = Document([group])

    original_refs = list(group.children)

    corrections = correct_reading_order(document)

    assert group.children == original_refs
    assert corrections == []


def test_does_not_reorder_items_from_different_pages():
    items = make_items([8, 7, 9, 10])
    items[1].prov[0].page_no = 4

    group = ListGroup(items)
    document = Document([group])

    original_refs = list(group.children)

    corrections = correct_reading_order(document)

    assert group.children == original_refs
    assert corrections == []


def test_does_not_reorder_items_from_different_columns():
    items = make_items([8, 7, 9, 10])

    # Move item 7 into a separate column.
    items[1].prov[0].bbox.l = 500
    items[1].prov[0].bbox.r = 700

    group = ListGroup(items)
    document = Document([group])

    original_refs = list(group.children)

    corrections = correct_reading_order(document)

    assert group.children == original_refs
    assert corrections == []


def test_does_not_modify_unrelated_groups():
    target_items = make_items([8, 7, 9, 10])
    unrelated_items = make_items([7, 8, 9, 10])

    target_group = ListGroup(target_items, "#/groups/0")
    unrelated_group = ListGroup(unrelated_items, "#/groups/1")

    document = Document([target_group, unrelated_group])

    unrelated_original_refs = list(unrelated_group.children)

    corrections = correct_reading_order(document)

    assert len(corrections) == 1
    assert unrelated_group.children == unrelated_original_refs


def test_does_not_reorder_non_consecutive_markers():
    items = make_items([8, 7, 9, 11])
    group = ListGroup(items)
    document = Document([group])

    original_refs = list(group.children)

    corrections = correct_reading_order(document)

    assert group.children == original_refs
    assert corrections == []
