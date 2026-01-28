# Knowledge Base API Documentation

## Overview

The Knowledge Base system provides a RESTful API for document management and hybrid search capabilities. This document describes all available endpoints, including the enhanced features for duplicate detection, batch uploads, and grouped search results.

## Base URL

```
http://localhost:5000/api
```

## Authentication

Currently, the API does not require authentication. This may be added in future versions.

## Common Response Format

All API responses follow a consistent JSON format:

**Success Response:**
```json
{
  "success": true,
  "data": { ... }
}
```

**Error Response:**
```json
{
  "success": false,
  "error": "Error message description"
}
```

## Endpoints

### Health Check

Check the health status of the Knowledge Base service.

**Endpoint:** `GET /api/health`

**Response:**

```json
{
  "status": "healthy",
  "message": "All services operational"
}
```

**Status Codes:**
- `200 OK` - Service is healthy
- `503 Service Unavailable` - Service is unhealthy

---

### Upload Document

Upload a single text document to the knowledge base with automatic duplicate detection.

**Endpoint:** `POST /api/upload`

**Request Body:**

```json
{
  "filename": "document.txt",
  "content": "Full text content of the document...",
  "user_choice": "skip"
}
```

**Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `filename` | string | Yes | Name of the file (must end with `.txt`) |
| `content` | string | Yes | Full text content of the document |
| `user_choice` | string | No | Duplicate handling option: `skip`, `replace`, or `keep_both` |

**Success Response (200 OK):**

```json
{
  "success": true,
  "document_id": "550e8400-e29b-41d4-a716-446655440000",
  "document_name": "document.txt",
  "chunk_count": 5,
  "message": "File uploaded successfully"
}
```

**Duplicate Detected Response (409 Conflict):**

```json
{
  "success": false,
  "duplicate_detected": true,
  "duplicate_info": {
    "filename_duplicate": true,
    "content_duplicate": true,
    "existing_doc_id": "550e8400-e29b-41d4-a716-446655440000"
  },
  "message": "Duplicate file detected"
}
```

**Error Responses:**

- `400 Bad Request` - Invalid request (missing fields, empty content, invalid file type)
- `500 Internal Server Error` - Server error during processing

**Duplicate Handling:**

When a duplicate is detected (409 response), the client should prompt the user to choose an action and resubmit the request with the `user_choice` parameter:

- **`skip`**: Do not upload the file; keep the existing document unchanged
- **`replace`**: Delete the existing document and upload the new version
- **`keep_both`**: Upload the new file with a modified filename (timestamp appended)

**Example:**

```bash
# Initial upload
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "example.txt",
    "content": "This is a test document."
  }'

# Handle duplicate by replacing
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "example.txt",
    "content": "This is a test document.",
    "user_choice": "replace"
  }'
```

---

### Batch Upload Documents

Upload multiple documents in a single request.

**Endpoint:** `POST /api/upload/batch`

**Request Body:**

```json
{
  "files": [
    {
      "filename": "document1.txt",
      "content": "Content of first document..."
    },
    {
      "filename": "document2.txt",
      "content": "Content of second document..."
    }
  ]
}
```

**Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `files` | array | Yes | Array of file objects, each with `filename` and `content` |

**Success Response (200 OK):**

```json
{
  "success": true,
  "results": [
    {
      "filename": "document1.txt",
      "status": "success",
      "message": "File uploaded successfully",
      "doc_id": "550e8400-e29b-41d4-a716-446655440000",
      "duplicate_info": null
    },
    {
      "filename": "document2.txt",
      "status": "duplicate_detected",
      "message": "Duplicate file detected",
      "doc_id": null,
      "duplicate_info": {
        "filename_duplicate": true,
        "content_duplicate": false,
        "existing_doc_id": "660e8400-e29b-41d4-a716-446655440001"
      }
    }
  ],
  "total": 2
}
```

**Error Responses:**

- `400 Bad Request` - Invalid request (no files provided)
- `500 Internal Server Error` - Server error during processing

**Batch Processing Behavior:**

- Files are processed sequentially
- Each file is checked for duplicates independently
- If a duplicate is detected, that file's status will be `duplicate_detected`
- Other files in the batch continue processing
- The client should handle duplicates individually and resubmit if needed

**Example:**

```bash
curl -X POST http://localhost:5000/api/upload/batch \
  -H "Content-Type: application/json" \
  -d '{
    "files": [
      {"filename": "doc1.txt", "content": "First document content"},
      {"filename": "doc2.txt", "content": "Second document content"}
    ]
  }'
```

---

### Search Documents

Search across all documents using hybrid search (BM25 + vector similarity) with enhanced result grouping.

**Endpoint:** `POST /api/search`

**Request Body:**

```json
{
  "query": "machine learning algorithms"
}
```

**Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `query` | string | Yes | Search query text |

**Success Response (200 OK):**

```json
{
  "success": true,
  "documents": [
    {
      "doc_id": "550e8400-e29b-41d4-a716-446655440000",
      "filename": "ml_introduction.txt",
      "aggregated_score": 0.87,
      "chunk_count": 5
    },
    {
      "doc_id": "660e8400-e29b-41d4-a716-446655440001",
      "filename": "ai_basics.txt",
      "aggregated_score": 0.72,
      "chunk_count": 3
    }
  ],
  "chunks_by_doc": {
    "550e8400-e29b-41d4-a716-446655440000": [
      {
        "chunk_id": "770e8400-e29b-41d4-a716-446655440002",
        "document_name": "ml_introduction.txt",
        "chunk_number": 2,
        "text": "Machine learning is a subset of artificial intelligence...",
        "score": 0.87,
        "bm25_score": 0.85,
        "vector_score": 0.89
      },
      {
        "chunk_id": "880e8400-e29b-41d4-a716-446655440003",
        "document_name": "ml_introduction.txt",
        "chunk_number": 5,
        "text": "Neural networks are a key component...",
        "score": 0.81,
        "bm25_score": 0.78,
        "vector_score": 0.84
      }
    ],
    "660e8400-e29b-41d4-a716-446655440001": [
      {
        "chunk_id": "990e8400-e29b-41d4-a716-446655440004",
        "document_name": "ai_basics.txt",
        "chunk_number": 1,
        "text": "Supervised learning requires labeled data...",
        "score": 0.72,
        "bm25_score": 0.70,
        "vector_score": 0.74
      }
    ]
  },
  "total_documents": 2
}
```

**Response Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `documents` | array | List of documents sorted by aggregated score (descending) |
| `documents[].doc_id` | string | Unique document identifier |
| `documents[].filename` | string | Document filename |
| `documents[].aggregated_score` | number | Maximum score among all chunks in the document (0.0-1.0) |
| `documents[].chunk_count` | number | Number of matching chunks in the document |
| `chunks_by_doc` | object | Map of document IDs to their matching chunks |
| `chunks_by_doc[doc_id]` | array | Chunks for a document, sorted by score (descending) |
| `chunks_by_doc[doc_id][].chunk_id` | string | Unique chunk identifier |
| `chunks_by_doc[doc_id][].document_name` | string | Document filename |
| `chunks_by_doc[doc_id][].chunk_number` | number | Position of chunk within document |
| `chunks_by_doc[doc_id][].text` | string | Chunk text content |
| `chunks_by_doc[doc_id][].score` | number | Combined relevance score (0.0-1.0) |
| `chunks_by_doc[doc_id][].bm25_score` | number | BM25 text matching score (0.0-1.0) |
| `chunks_by_doc[doc_id][].vector_score` | number | Vector similarity score (0.0-1.0) |
| `total_documents` | number | Total number of documents in results |

**Error Responses:**

- `400 Bad Request` - Invalid request (missing or empty query)
- `500 Internal Server Error` - Server error during search

**Search Behavior:**

- **Hybrid Search**: Combines BM25 (text matching) and vector similarity (semantic matching)
- **Score Threshold**: Only chunks with score ≥ 0.5 are included in results
- **Document Grouping**: Results are grouped by document with aggregated scores
- **Sorting**: Documents sorted by aggregated score; chunks within documents sorted by individual score
- **Aggregated Score**: The maximum score among all chunks in a document

**Example:**

```bash
curl -X POST http://localhost:5000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "neural networks"}'
```

---

## Error Codes

| Status Code | Description |
|-------------|-------------|
| `200 OK` | Request successful |
| `400 Bad Request` | Invalid request parameters or body |
| `409 Conflict` | Duplicate file detected (upload only) |
| `500 Internal Server Error` | Server error during processing |
| `503 Service Unavailable` | Service is unhealthy or unavailable |

## Rate Limiting

Currently, there is no rate limiting implemented. This may be added in future versions.

## File Size Limits

- Maximum file size: 10 MB (configurable via `MAX_FILE_SIZE` environment variable)
- Supported file types: `.txt` only

## Search Configuration

The search behavior can be configured via environment variables:

- `BM25_WEIGHT`: Weight for BM25 search (0.0-1.0, default: 0.5)
- `VECTOR_WEIGHT`: Weight for vector search (0.0-1.0, default: 0.5)
- `SEARCH_LIMIT`: Maximum number of results per document (default: 10)

## Chunking Configuration

Documents are automatically split into chunks for processing:

- `CHUNK_SIZE`: Maximum characters per chunk (default: 1000)
- Chunking preserves paragraph and sentence boundaries
- Overlapping chunks ensure context continuity

## Examples

### Complete Upload and Search Workflow

```bash
# 1. Upload a document
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "ai_guide.txt",
    "content": "Artificial intelligence is transforming technology..."
  }'

# Response:
# {
#   "success": true,
#   "document_id": "550e8400-e29b-41d4-a716-446655440000",
#   "document_name": "ai_guide.txt",
#   "chunk_count": 3
# }

# 2. Search for content
curl -X POST http://localhost:5000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "artificial intelligence"}'

# Response:
# {
#   "success": true,
#   "documents": [
#     {
#       "doc_id": "550e8400-e29b-41d4-a716-446655440000",
#       "filename": "ai_guide.txt",
#       "aggregated_score": 0.92,
#       "chunk_count": 2
#     }
#   ],
#   "chunks_by_doc": { ... },
#   "total_documents": 1
# }
```

### Handling Duplicates

```bash
# 1. Upload a document
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.txt",
    "content": "Test content"
  }'

# 2. Try to upload the same file again
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.txt",
    "content": "Test content"
  }'

# Response (409 Conflict):
# {
#   "success": false,
#   "duplicate_detected": true,
#   "duplicate_info": {
#     "filename_duplicate": true,
#     "content_duplicate": true,
#     "existing_doc_id": "550e8400-e29b-41d4-a716-446655440000"
#   }
# }

# 3. Handle duplicate by replacing
curl -X POST http://localhost:5000/api/upload \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "test.txt",
    "content": "Updated test content",
    "user_choice": "replace"
  }'

# Response (200 OK):
# {
#   "success": true,
#   "document_id": "660e8400-e29b-41d4-a716-446655440001",
#   "document_name": "test.txt",
#   "chunk_count": 1
# }
```

## Client Libraries

Currently, no official client libraries are available. The API can be accessed using any HTTP client library in your preferred programming language.

### Python Example

```python
import requests

# Upload a document
response = requests.post(
    'http://localhost:5000/api/upload',
    json={
        'filename': 'example.txt',
        'content': 'This is example content.'
    }
)
print(response.json())

# Search documents
response = requests.post(
    'http://localhost:5000/api/search',
    json={'query': 'example'}
)
results = response.json()
for doc in results['documents']:
    print(f"Document: {doc['filename']} (score: {doc['aggregated_score']})")
```

### JavaScript Example

```javascript
// Upload a document
fetch('http://localhost:5000/api/upload', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    filename: 'example.txt',
    content: 'This is example content.'
  })
})
  .then(response => response.json())
  .then(data => console.log(data));

// Search documents
fetch('http://localhost:5000/api/search', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({query: 'example'})
})
  .then(response => response.json())
  .then(data => {
    data.documents.forEach(doc => {
      console.log(`Document: ${doc.filename} (score: ${doc.aggregated_score})`);
    });
  });
```

## Support

For issues or questions, please refer to the main project documentation or open an issue in the project repository.
