"""Streamlit test console for the Dynamic Document Ingestion API.

Start the API first:   uvicorn app.main:app --reload
Then start this app:   streamlit run streamlit_app.py
"""

import io
import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
UPLOAD_PATH = "/api/v1/documents/upload"
# The first PDF downloads the Docling/RapidOCR models, so allow a long wait.
UPLOAD_TIMEOUT_SECONDS = 900

st.set_page_config(
    page_title="Document Ingestion Tester",
    page_icon=":material/description:",
    layout="wide",
)


# ---------------------------------------------------------------- API calls

def check_health(api_url: str) -> tuple[bool, str]:
    try:
        response = httpx.get(f"{api_url}/health", timeout=5)
    except httpx.HTTPError as error:
        return False, f"Cannot reach the API: {error.__class__.__name__}"

    if response.status_code == 200 and response.json().get("status") == "healthy":
        return True, "API is healthy"

    return False, f"Unexpected response: HTTP {response.status_code}"


def upload(api_url: str, filename: str, content: bytes, mime: str) -> httpx.Response:
    return httpx.post(
        f"{api_url}{UPLOAD_PATH}",
        files={"file": (filename, content, mime)},
        timeout=UPLOAD_TIMEOUT_SECONDS,
    )


def error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def make_docx(entries: list[tuple[str, str]]) -> bytes:
    buffer = io.BytesIO()

    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)

    return buffer.getvalue()


DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)

# (name, filename, content, mime type, expected HTTP status)
AUTOMATED_CHECKS = [
    (
        "Valid TXT is processed",
        "check.txt",
        b"# Test Heading\n\nEnterprise document automated check.",
        "text/plain",
        200,
    ),
    (
        "Fake PDF (wrong content) is rejected",
        "fake.pdf",
        b"This is not a PDF",
        "application/pdf",
        415,
    ),
    (
        "Unsupported extension (.exe) is rejected",
        "malicious.exe",
        b"Some content",
        "application/octet-stream",
        415,
    ),
    (
        "Empty file is rejected",
        "empty.txt",
        b"",
        "text/plain",
        400,
    ),
    (
        "Binary data in a TXT file is rejected",
        "binary.txt",
        b"\xff\xfe\x00\x01 not utf-8",
        "text/plain",
        415,
    ),
    (
        "Corrupted DOCX is rejected",
        "corrupted.docx",
        b"Not a valid DOCX archive",
        DOCX_MIME,
        415,
    ),
    (
        "Valid DOCX returns 'not implemented'",
        "valid.docx",
        make_docx(
            [
                ("[Content_Types].xml", "<Types/>"),
                ("word/document.xml", "<document/>"),
            ]
        ),
        DOCX_MIME,
        501,
    ),
]


def run_automated_checks(api_url: str) -> list[dict]:
    rows = []

    for name, filename, content, mime, expected in AUTOMATED_CHECKS:
        try:
            response = upload(api_url, filename, content, mime)
            actual = response.status_code
            detail = (
                "completed" if actual == 200 else error_detail(response)
            )
        except httpx.HTTPError as error:
            actual = None
            detail = f"Request failed: {error.__class__.__name__}"

        rows.append(
            {
                "Result": "✅ Pass" if actual == expected else "❌ Fail",
                "Check": name,
                "Expected": expected,
                "Actual": actual,
                "API message": detail,
            }
        )

    return rows


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Connection")

    api_url = st.text_input("API base URL", DEFAULT_API_URL).rstrip("/")

    healthy, health_message = check_health(api_url)

    if healthy:
        st.success(health_message, icon=":material/check_circle:")
    else:
        st.error(health_message, icon=":material/error:")
        st.caption("Start the API in another terminal:")
        st.code("uvicorn app.main:app --reload", language="powershell")

    st.button("Re-check connection")
    st.link_button("Open Swagger docs", f"{api_url}/docs")


# --------------------------------------------------------------------- main

st.title("Document Ingestion Tester")
st.caption(
    "Upload a document, send it to the FastAPI pipeline, and inspect the "
    "Markdown, metadata, and chunks it returns."
)

upload_tab, checks_tab = st.tabs(["Upload a document", "Automated checks"])

with upload_tab:
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "docx"],
        help="PDF and TXT are processed. DOCX is expected to return HTTP 501.",
    )

    if st.button(
        "Process document",
        type="primary",
        disabled=uploaded_file is None or not healthy,
    ):
        started = time.perf_counter()

        with st.spinner(
            "Processing... PDFs can take a few minutes, especially the first one."
        ):
            try:
                response = upload(
                    api_url,
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
                st.session_state.last_result = {
                    "filename": uploaded_file.name,
                    "status_code": response.status_code,
                    "seconds": time.perf_counter() - started,
                    "body": (
                        response.json()
                        if response.status_code == 200
                        else {"detail": error_detail(response)}
                    ),
                }
            except httpx.HTTPError as error:
                st.session_state.last_result = {
                    "filename": uploaded_file.name,
                    "status_code": None,
                    "seconds": time.perf_counter() - started,
                    "body": {"detail": f"Request failed: {error!r}"},
                }

    result = st.session_state.get("last_result")

    if result is None:
        st.info("Upload a file and click **Process document** to see results.")

    elif result["status_code"] != 200:
        st.error(
            f"**{result['filename']}** was not processed "
            f"(HTTP {result['status_code']}): {result['body']['detail']}"
        )

    else:
        body = result["body"]
        metadata = body["metadata"]
        chunks = body["chunks"]

        st.success(
            f"**{result['filename']}** processed in {result['seconds']:.1f} s"
        )

        columns = st.columns(4)
        columns[0].metric("Pages", metadata.get("page_count"))
        columns[1].metric("Chunks", body["total_chunks"])
        columns[2].metric("Parser", metadata.get("parser"))
        columns[3].metric(
            "File size", f"{metadata.get('file_size_bytes', 0) / 1024:.1f} KB"
        )
        st.caption(f"Document ID: `{body['document_id']}`")

        markdown_tab, chunks_tab, metadata_tab, raw_tab = st.tabs(
            ["Markdown", "Chunks", "Metadata", "Raw response"]
        )

        with markdown_tab:
            show_source = st.toggle("Show Markdown source")

            if show_source:
                st.code(body["markdown"], language="markdown")
            else:
                st.markdown(body["markdown"])

            st.download_button(
                "Download Markdown",
                body["markdown"],
                file_name=body["markdown_file"],
                mime="text/markdown",
            )

        with chunks_tab:
            content_types = sorted(
                {chunk["metadata"]["content_type"] for chunk in chunks}
            )
            selected_types = st.multiselect(
                "Content type", content_types, default=content_types
            )

            visible_chunks = [
                chunk
                for chunk in chunks
                if chunk["metadata"]["content_type"] in selected_types
            ]

            st.dataframe(
                [
                    {
                        "Index": chunk["metadata"]["chunk_index"],
                        "Type": chunk["metadata"]["content_type"],
                        "Pages": ", ".join(
                            str(page)
                            for page in chunk["metadata"]["page_numbers"]
                        ),
                        "Section": chunk["metadata"]["section_heading"],
                        "Characters": len(chunk["markdown"]),
                        "Preview": chunk["markdown"][:120],
                    }
                    for chunk in visible_chunks
                ],
                hide_index=True,
            )

            for chunk in visible_chunks:
                chunk_meta = chunk["metadata"]
                label = (
                    f"Chunk {chunk_meta['chunk_index']} · "
                    f"{chunk_meta['content_type']} · "
                    f"{chunk_meta['section_heading'] or 'no heading'}"
                )

                with st.expander(label):
                    st.markdown(chunk["markdown"])
                    st.json(chunk_meta, expanded=False)

            st.download_button(
                "Download chunks JSON",
                json.dumps(chunks, indent=4, ensure_ascii=False),
                file_name=body["chunks_file"],
                mime="application/json",
            )

        with metadata_tab:
            st.json(
                {
                    key: value
                    for key, value in metadata.items()
                    if key != "chunks"
                }
            )

        with raw_tab:
            st.json(body, expanded=1)

with checks_tab:
    st.write(
        "Sends seven small built-in files to the upload endpoint and compares "
        "each HTTP status with the expected one. The valid TXT check saves "
        "one small result in `data/processed`."
    )

    if st.button("Run automated checks", disabled=not healthy):
        with st.spinner("Running checks..."):
            st.session_state.check_rows = run_automated_checks(api_url)

    rows = st.session_state.get("check_rows")

    if rows:
        passed = sum(row["Result"].startswith("✅") for row in rows)

        if passed == len(rows):
            st.success(f"All {len(rows)} checks passed.")
        else:
            st.error(f"{passed} of {len(rows)} checks passed.")

        st.dataframe(rows, hide_index=True)
