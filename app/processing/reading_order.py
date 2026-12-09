import re


_MARKER_PATTERN = re.compile(r"^\s*(\d+)\s*[.)]")
_MAX_VERTICAL_OVERLAP_POINTS = 8.0
_MIN_HORIZONTAL_OVERLAP_RATIO = 0.50


def _get_item_geometry(item):
    """Return page number and bounding box for a single-page item."""

    if not item.prov:
        return None

    page_numbers = {prov.page_no for prov in item.prov}

    if len(page_numbers) != 1:
        return None

    provenance = item.prov[0]
    bbox = provenance.bbox

    if bbox is None:
        return None

    try:
        left = float(bbox.l)
        right = float(bbox.r)
        top = float(bbox.t)
        bottom = float(bbox.b)
    except (TypeError, ValueError):
        return None

    if right <= left:
        return None

    origin = str(
        getattr(bbox.coord_origin, "value", bbox.coord_origin)
    ).upper()

    return {
        "page_no": provenance.page_no,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "bottom_left": "BOTTOMLEFT" in origin,
    }


def _get_numbered_marker(item):
    """Return the integer represented by an enumerated list marker."""

    if type(item).__name__ != "ListItem":
        return None

    if not getattr(item, "enumerated", False):
        return None

    marker = getattr(item, "marker", "")

    match = _MARKER_PATTERN.match(marker)

    if not match:
        return None

    return int(match.group(1))


def _has_sufficient_horizontal_overlap(first, second):
    intersection = max(
        0.0,
        min(first["right"], second["right"])
        - max(first["left"], second["left"]),
    )

    first_width = first["right"] - first["left"]
    second_width = second["right"] - second["left"]

    minimum_width = min(first_width, second_width)

    if minimum_width <= 0:
        return False

    return (
        intersection / minimum_width
        >= _MIN_HORIZONTAL_OVERLAP_RATIO
    )


def _vertical_overlap(first, second):
    """Calculate overlap between two vertically adjacent items."""

    if first["bottom_left"]:
        return max(0.0, second["top"] - first["bottom"])

    return max(0.0, first["bottom"] - second["top"])


def _get_top_to_bottom_key(geometry):
    """Create a sorting key independent of PDF coordinate origin."""

    if geometry["bottom_left"]:
        return -geometry["top"]

    return geometry["top"]


def _correct_list_group(document, group):
    """
    Correct a numbered ListGroup only when page geometry independently
    confirms a consecutive ascending marker sequence.
    """

    if type(group).__name__ != "ListGroup":
        return None

    if len(group.children) < 2:
        return None

    records = []

    for child_ref in group.children:
        item = child_ref.resolve(document)

        marker_number = _get_numbered_marker(item)

        if marker_number is None:
            return None

        geometry = _get_item_geometry(item)

        if geometry is None:
            return None

        records.append({
            "ref": child_ref,
            "marker": marker_number,
            "geometry": geometry,
        })

    page_numbers = {
        record["geometry"]["page_no"]
        for record in records
    }

    if len(page_numbers) != 1:
        return None

    original_markers = [
        record["marker"] for record in records
    ]

    spatial_records = sorted(
        records,
        key=lambda record: _get_top_to_bottom_key(
            record["geometry"]
        ),
    )

    spatial_markers = [
        record["marker"] for record in spatial_records
    ]

    # The spatial sequence must be strictly consecutive and ascending.
    expected_markers = list(
        range(
            spatial_markers[0],
            spatial_markers[0] + len(spatial_markers),
        )
    )

    if spatial_markers != expected_markers:
        return None

    # If the original order is already correct, do nothing.
    if original_markers == spatial_markers:
        return None

    # Confirm that adjacent items belong to the same text column.
    for index in range(len(spatial_records) - 1):
        upper = spatial_records[index]["geometry"]
        lower = spatial_records[index + 1]["geometry"]

        if not _has_sufficient_horizontal_overlap(upper, lower):
            return None

        if upper["bottom_left"] != lower["bottom_left"]:
            return None

        if (
            _vertical_overlap(upper, lower)
            > _MAX_VERTICAL_OVERLAP_POINTS
        ):
            return None

    # Change only the references inside this verified ListGroup.
    group.children[:] = [
        record["ref"] for record in spatial_records
    ]

    return {
        "group_ref": group.self_ref,
        "page_number": next(iter(page_numbers)),
        "original_markers": original_markers,
        "corrected_markers": spatial_markers,
    }


def correct_reading_order(document):
    """
    Apply conservative geometry-based corrections to numbered list groups.

    Returns an audit list describing every correction.
    """

    corrections = []

    for group in document.groups:
        correction = _correct_list_group(document, group)

        if correction:
            corrections.append(correction)

    return corrections
