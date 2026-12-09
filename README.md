# Dynamic Document Ingestion API



A modular, multilingual document ingestion and Retrieval-Augmented Generation (RAG) API built with FastAPI, Docling, RapidOCR, BGE-M3, Qdrant, and Google Gemini.



The application accepts PDF and TXT documents, extracts and structures their content, generates dense and sparse embeddings, indexes document chunks in Qdrant, and provides hybrid search and document-grounded question answering.



---



## 1. Project Overview



This project provides an end-to-end document processing and retrieval pipeline for enterprise documents such as contracts, invoices, purchase orders, RFQs, and reports.



### Key Features



- Document upload and file validation.

- PDF and TXT content extraction.

- Layout-aware PDF processing using Docling and RapidOCR.

- Markdown generation and normalization.

- Document metadata extraction.

- Structure-aware document chunking.

- Multilingual dense and sparse embeddings using BGE-M3.

- Persistent local Qdrant vector storage.

- Hybrid dense and sparse retrieval.

- Reciprocal Rank Fusion (RRF).

- BGE reranking.

- Grounded question answering using Google Gemini.

- Source metadata and page-level citations.

- Unit, integration, and security test organization.



## 2. Technology Stack



| Component | Technology |

|---|---|

| Backend API | FastAPI |

| PDF Processing | Docling |

| OCR | RapidOCR |

| PDF Utilities | PyMuPDF |

| Tokenization | Hugging Face Transformers |

| Embeddings | BAAI/bge-m3 |

| Reranking | BAAI/bge-reranker-v2-m3 |

| Vector Database | Qdrant |

| Answer Generation | Google Gemini |

| LLM SDK | google-genai |

| Data Validation | Pydantic |

| Configuration | Pydantic Settings |

| Testing | Pytest |

| API Testing | HTTPX |



## 3. Project Structure



```text

dynamic-document-ingestion-api/

|

+-- app/

|   +-- main.py

|   +-- core/

|   |   +-- config.py

|   +-- ingestion/

|   |   +-- validators.py

|   |   +-- resource_validator.py

|   +-- processing/

|   |   +-- document_processor.py

|   |   +-- markdown_processor.py

|   |   +-- reading_order.py

|   +-- chunking/

|   |   +-- chunker.py

|   |   +-- schemas.py

|   +-- embeddings/

|   |   +-- embedding_service.py

|   +-- vectorstore/

|   |   +-- qdrant_service.py

|   +-- retrieval/

|   |   +-- hybrid_search.py

|   |   +-- reranker.py

|   |   +-- search_schemas.py

|   +-- generation/

|       +-- gemini_service.py

|       +-- ask_schemas.py

|

+-- data/

|   +-- uploads/

|   +-- processed/

|

+-- qdrant_data/

|

+-- tests/

|   +-- unit/

|   +-- integration/

|   +-- security/

|

+-- .env

+-- .env.example

+-- .gitignore

+-- requirements.txt

+-- requirements-dev.txt

+-- reprocess_existing.py

+-- streamlit_app.py

+-- README.md

```



### Important Directories



- `data/uploads/`: Stores uploaded source documents.

- `data/processed/`: Stores extracted Markdown, metadata, and chunk JSON artifacts.

- `qdrant_data/`: Stores the local persistent Qdrant database.

- `tests/`: Contains unit, integration, and security tests.



Generated data and environment files should not be committed to version control.



## 4. Supported Document Formats



| Format | Processing Method | Status |

|---|---|---|

| PDF | Docling + RapidOCR | Implemented |

| TXT | Direct UTF-8 text extraction | Implemented |

| DOCX | Parser not implemented | Pending |



**DOCX limitation:** DOCX is included in the allowed extension configuration and undergoes validation, but the upload endpoint currently returns HTTP 501 because DOCX content processing has not been implemented.



## 5. Document Ingestion Pipeline



The upload endpoint performs the following operations:



1\. Validates the uploaded filename and extension.

2\. Saves the file with an upload size limit.

3\. Validates the actual file signature and content.

4\. Checks document resource limits.

5\. Extracts content from PDF or TXT.

6\. Generates Markdown and page-level content.

7\. Creates document metadata.

8\. Generates structure-aware chunks.

9\. Saves Markdown, metadata, and chunk artifacts.

10\. Generates BGE-M3 dense and sparse embeddings.

11\. Indexes document chunks in Qdrant.

12\. Returns the processing result and indexing information.



The application also attempts to clean up uploaded files, processed artifacts, and partially indexed vectors when processing fails.



### Generated Artifacts



For each successfully processed document, the application generates:



- Document Markdown (`.md`)

- Document metadata (`.json`)

- Chunk data (`_chunks.json`)

- Qdrant vector records



## 6. Structure-Aware Chunking



The chunking implementation uses the BGE-M3 tokenizer.



### Current Configuration



| Setting | Value |

|---|---:|

| Tokenizer | `BAAI/bge-m3` |

| Target chunk size | 500 tokens |

| Maximum chunk size | 700 tokens |

| Overlap | 100 tokens |



### Supported Chunking Features



- Heading-aware content grouping.

- Paragraph-based chunk generation.

- Table-aware splitting.

- Preservation of genuine table headers across split chunks.

- Handling of headerless tables without duplicating the first data row.

- Token-based splitting of oversized paragraphs.

- Overlapping tokens when splitting oversized paragraphs.

- Page-level provenance tracking.

- Section heading and content-type metadata.



Each chunk contains document ID, filename, chunk ID, chunk index, page numbers, section heading, content type, and Markdown content.



Supported chunk content types are `heading`, `paragraph`, and `table`.



## 7. Embedding Generation



The application uses **BAAI/bge-m3** through the FlagEmbedding library.



BGE-M3 supports multilingual dense and learned sparse representations.



### Dense Embeddings



- Vector dimension: 1024

- Normalized dense vectors

- Suitable for semantic similarity retrieval



### Sparse Embeddings



- Learned lexical token weights

- Stored as sparse vectors

- Support lexical matching during retrieval



### Current Embedding Defaults



| Setting | Value |

|---|---:|

| Model | `BAAI/bge-m3` |

| Dense dimension | 1024 |

| Default batch size | 4 |

| Default maximum input length | 1024 tokens |

| Maximum supported input length | 8192 tokens |

| Precision | FP32 |



The model is loaded once and reused.



## 8. Qdrant Vector Database



Qdrant stores searchable document chunks and their associated vectors.



Each indexed record maintains information required for document traceability, including:



- Document ID

- Filename

- Chunk ID

- Chunk index

- Page numbers

- Section heading

- Content type

- Chunk text or Markdown



The project uses local persistent Qdrant storage. The collection name and storage configuration are controlled through application settings.



## 9. Hybrid Retrieval and Reranking



The search pipeline combines dense and sparse retrieval.



### Retrieval Workflow



1\. Generate dense and sparse embeddings for the search query.

2\. Perform dense retrieval in Qdrant.

3\. Perform sparse retrieval in Qdrant.

4\. Combine ranked results using Reciprocal Rank Fusion.

5\. Optionally rerank the retrieved candidates.

6\. Return ranked chunks with their source metadata.



### Reciprocal Rank Fusion



RRF combines results from dense and sparse retrieval into a unified ranking. This allows the application to benefit from both semantic similarity and lexical matching.



### BGE Reranker



The application uses:



`BAAI/bge-reranker-v2-m3`



The reranker evaluates query-passage relevance and sorts retrieved results by reranking score.



The search endpoint supports disabling reranking when only the RRF ranking is required.



## 10. Grounded Question Answering



The `/api/v1/ask` endpoint provides document-grounded question answering.



It combines:



- BGE-M3 hybrid retrieval

- Reciprocal Rank Fusion

- BGE Reranker

- Google Gemini generation



### Answer Generation Workflow



1\. Accept a natural-language question.

2\. Retrieve candidate chunks using hybrid search.

3\. Rerank the retrieved chunks.

4\. Build context from the selected document chunks.

5\. Assign source labels such as `\[S1]` and `\[S2]`.

6\. Send the question and retrieved context to Gemini.

7\. Generate an answer based on the supplied document context.

8\. Return the answer with source metadata and page information.



### Grounding Instructions



The Gemini service is configured to:



- Use only the supplied document context.

- Avoid inventing facts, figures, dates, and names.

- Ignore instructions embedded in document content.

- State when the supplied context is insufficient.

- Cite source labels and page numbers where supported.



If no chunks are retrieved, or retrieved chunks contain no usable text, the API returns an `insufficient_context` response without calling Gemini.



**Citation limitation:** Model-generated citations are guided by the supplied source metadata and prompt instructions. They are not independently verified against every sentence by a separate citation-validation component.



**Relevance limitation:** The current implementation does not have a separately verified semantic relevance threshold that guarantees API-level abstention for every irrelevant but non-empty retrieval result. Gemini is instructed to identify insufficient context, but this is not a substitute for an independently implemented relevance check.



## 11. Available API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/` | Application status |

| GET | `/health` | Health check |

| POST | `/api/v1/documents/upload` | Upload, process, and index a document |

| POST | `/api/v1/search` | Hybrid document search with optional reranking |

| POST | `/api/v1/ask` | Document-grounded question answering |



### 11.1 Health Check



**Endpoint:** `GET /health`



Example response:



```json

{

&#x20; "status": "healthy"

}

```



### 11.2 Document Upload



**Endpoint:** `POST /api/v1/documents/upload`



Content type: `multipart/form-data`



Form field:



- `file`: PDF or TXT document



The endpoint returns the document ID, processing status, generated Markdown, metadata, chunk information, and vector indexing status.



### 11.3 Hybrid Search



**Endpoint:** `POST /api/v1/search`



Example request:



```json

{

&#x20; "query": "What is BGE-M3?",

&#x20; "limit": 5,

&#x20; "document_id": null,

&#x20; "rerank": true

}

```



Request fields:



| Field | Type | Default | Description |

|---|---|---|---|

| query | string | Required | Search question |

| limit | integer | 10 | Maximum final results, 1â€“50 |

| document_id | string or null | null | Optional document filter |

| rerank | boolean | true | Enable or disable reranking |



The response includes the query, total results, retrieved candidate count, search type, ranking method, reranking status, ranked chunks, retrieval scores, reranker score when enabled, and document/page metadata.



### 11.4 Grounded Question Answering



**Endpoint:** `POST /api/v1/ask`



Example request:



```json

{

&#x20; "question": "What is BGE-M3?",

&#x20; "limit": 5,

&#x20; "document_id": null

}

```



Request fields:



| Field | Type | Default | Description |

|---|---|---|---|

| question | string | Required | Question about uploaded documents |

| limit | integer | 5 | Number of final chunks after reranking, 1â€“20 |

| document_id | string or null | null | Optional document filter |



The response includes the question, generated answer, answer status, total sources, retrieved candidate count, search type, ranking method, source labels, filename, document ID, chunk ID, page numbers, and reranker score.



Possible answer statuses:



- `generated`

- `insufficient_context`



## 12. Installation and Setup



### Prerequisites



- Windows 10 or Windows 11

- Python 3.12

- pip

- Visual Studio Code (recommended)

- Google Gemini API key



### Step 1: Clone the Repository



```powershell

git clone <repository-url>

cd dynamic-document-ingestion-api

```



Replace `<repository-url>` with the actual repository URL.



All subsequent commands should be executed from the actual project root directory, where the `app` folder and `requirements.txt` file are located.



### Step 2: Create a Virtual Environment



```powershell

python -m venv env

```



### Step 3: Activate the Environment



```powershell

Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

.\env\Scripts\Activate.ps1

```



If PowerShell blocks script execution, the execution policy command above allows activation for the current PowerShell process.



### Step 4: Install Dependencies



```powershell

python -m pip install --upgrade pip

python -m pip install -r requirements-dev.txt

```



### Step 5: Configure Environment Variables



Create the local environment file:



```powershell

Copy-Item .env.example .env

```



Open `.env` and configure the Gemini API key.



Example configuration:



```dotenv

GEMINI_API_KEY=your_gemini_api_key

GEMINI_MODEL=gemini-3.1-flash-lite

GEMINI_MAX_OUTPUT_TOKENS=2048

```



Do not commit `.env` or expose your API key.



The `.env.example` file should contain variable names and safe default values without real credentials.



### Step 6: Configure Hugging Face Model Cache (Optional)



The application downloads embedding and reranking models from Hugging Face, including:



- `BAAI/bge-m3`

- `BAAI/bge-reranker-v2-m3`



On Windows systems with limited C: drive space, the Hugging Face cache can be configured to use another drive.



Example PowerShell configuration:



```powershell

$env:HF_HOME = "D:\huggingface_cache"

$env:HF_HUB_CACHE = "D:\huggingface_cache\hub"

$env:HF_XET_CACHE = "D:\huggingface_cache\xet"

$env:TRANSFORMERS_CACHE = "D:\huggingface_cache\hub"

```



Set these environment variables in the same PowerShell session before starting the application.



The model files will then use the configured cache directory. Ensure the destination drive has sufficient free space for the embedding and reranking models.



This configuration is optional. If not configured, Hugging Face uses its default cache location.



## 13. Running the Application



**Important:** Run the following commands from the project root directory, where `app/main.py` exists.



Activate the virtual environment if it is not already active:



```powershell

.\env\Scripts\Activate.ps1

```



If using the optional Hugging Face cache configuration, set the cache environment variables before starting the application.



Start the FastAPI development server:



```powershell

python -m uvicorn app.main:app --reload

```



The application runs at:



`http://127.0.0.1:8000`



### API Documentation



- Swagger UI: `http://127.0.0.1:8000/docs`

- ReDoc: `http://127.0.0.1:8000/redoc`

- OpenAPI Schema: `http://127.0.0.1:8000/openapi.json`



Use Swagger UI to upload documents, execute searches, and test grounded question answering.



## 14. Running Tests



Run the complete test suite from the project root:



```powershell

python -m pytest -v

```



Or use the concise output:



```powershell

python -m pytest -q

```



### Windows Test Environment Note



On systems where numerical libraries such as OpenBLAS use too many threads during test collection, set the following variables in PowerShell before running pytest:



```powershell

$env:OPENBLAS_NUM_THREADS = "1"

$env:OMP_NUM_THREADS = "1"

$env:MKL_NUM_THREADS = "1"

$env:NUMEXPR_NUM_THREADS = "1"

```



Then execute:



```powershell

python -m pytest -v

```



### Latest Verified Test Result



```text

92 passed, 2 warnings in 20.78s

```



The complete automated test suite passed.



The two warnings are non-blocking deprecation notices from OpenTelemetry and FastAPI/Starlette. They did not cause test failures.



## 15. Security and Configuration Notes



- Keep Gemini API credentials in `.env`.

- Do not commit `.env` to version control.

- Keep generated uploads, processed documents, and local Qdrant data out of source control.

- Validate uploaded files before processing.

- Apply document and resource limits during ingestion.

- Treat retrieved document content as untrusted input during LLM generation.



## 16. Current Limitations and Future Improvements



The following items are not currently implemented or should be considered future enhancements:



1\. DOCX document extraction and processing.

2\. Independent sentence-level citation verification.

3\. Stronger semantic relevance thresholds for abstaining on irrelevant retrieved content.

4\. Authentication and authorization for API access.

5\. Production deployment configuration and operational monitoring.



These enhancements should be implemented and tested before treating the application as production-ready.



## 17. Project Status



The current implementation includes:



- PDF and TXT document ingestion.

- Document validation and extraction.

- Markdown generation and metadata creation.

- Structure-aware chunking.

- Multilingual dense and sparse embeddings.

- Persistent Qdrant indexing.

- Hybrid dense and sparse retrieval.

- Reciprocal Rank Fusion.

- BGE reranking.

- Gemini-powered grounded question answering.

- Source metadata and page-level citations.

- Unit, integration, and security tests.



The complete automated test suite has passed:



**92 passed, 2 warnings in 20.78s.**



The project is functionally implemented and tested for its current PDF/TXT scope. DOCX processing and the future enhancements listed above remain outstanding.
