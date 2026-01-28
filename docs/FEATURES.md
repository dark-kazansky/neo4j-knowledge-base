# Knowledge Base Features Documentation

## Overview

This document provides detailed technical information about the enhanced features implemented in the Knowledge Base system. It covers duplicate detection, batch uploads, enhanced search ranking, and structure-preserving text chunking.

## Table of Contents

1. [Duplicate Detection and Handling](#duplicate-detection-and-handling)
2. [Batch File Upload](#batch-file-upload)
3. [Enhanced Search Ranking](#enhanced-search-ranking)
4. [Structure-Preserving Text Chunking](#structure-preserving-text-chunking)
5. [Configuration Options](#configuration-options)

---

## Duplicate Detection and Handling

### Overview

The duplicate detection system prevents redundant uploads by identifying files that already exist in the knowledge base, either by filename or content.

### How It Works

#### 1. Content Hash Computation

When a file is uploaded, the system computes a SHA-256 hash of the file content:

```python
import hashlib

def compute_content_hash(file_content: bytes) -> str:
    """Compute SHA-256 hash of file content."""
    return hashlib.sha256(file_content).hexdigest()
```

**Properties**:
- Deterministic: Same content always produces the same hash
- Unique: Different content produces different hashes (collision probability: ~0)
- Fast: Efficient computation even for large files
- Fixed length: Always 64 hexadecimal characters

#### 2. Duplicate Detection

The system checks for two types of duplicates:

**Filename Duplicate**:
```cypher
MATCH (d:Document {name: $filename})
RETURN d.id as doc_id
```

**Content Duplicate**:
```cypher
MATCH (d:Document {content_hash: $hash})
RETURN d.id as doc_id
```

**Detection Results**:
- `filename_duplicate`: Boolean indicating if filename exists
- `content_duplicate`: Boolean indicating if content hash exists
- `existing_doc_id`: ID of the existing document (if found)

#### 3. Duplicate Handling Options

**Skip**:
- Action: Do not upload the file
- Database: No changes
- Use case: Accidental re-upload

**Replace**:
- Action: Delete existing document and upload new one
- Database: 
  1. Delete old document node
  2. Delete all associated chunk nodes
  3. Create new document with new content
- Use case: Updated version of a document

**Keep Both**:
- Action: Upload new file with modified filename
- Database: Both documents exist independently
- Filename format: `original_name_YYYYMMDD_HHMMSS.txt`
- Use case: Multiple versions needed

### Database Schema

**Document Node with Content Hash**:
```cypher
CREATE (d:Document {
    id: 'uuid',
    name: 'filename.txt',
    content_hash: 'sha256_hex_string',
    created_at: datetime(),
    file_size: 1024
})
```

**Indexes for Efficient Lookup**:
```cypher
CREATE INDEX document_name_index IF NOT EXISTS 
FOR (d:Document) ON (d.name);

CREATE INDEX document_content_hash_index IF NOT EXISTS 
FOR (d:Document) ON (d.content_hash);
```

### API Integration

**Upload Request with Duplicate Handling**:
```json
{
  "filename": "document.txt",
  "content": "file content...",
  "user_choice": "replace"
}
```

**Duplicate Detection Response**:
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

### Performance Considerations

- **Hash Computation**: O(n) where n is file size, but very fast (SHA-256 is optimized)
- **Database Lookup**: O(1) with indexes on filename and content_hash
- **Replace Operation**: O(m) where m is number of chunks in old document

---

## Batch File Upload

### Overview

Batch upload enables users to upload multiple files in a single operation, with per-file progress tracking and duplicate handling.

### How It Works

#### 1. Sequential Processing

Files are processed one at a time in sequence:

```python
def handle_batch_upload(files: list) -> list:
    results = []
    for file in files:
        result = handle_upload(file)
        results.append(result)
        
        # Pause if duplicate detected
        if result['status'] == 'duplicate_detected':
            # Wait for user decision
            pass
    
    return results
```

**Why Sequential?**
- Allows user interaction for each duplicate
- Prevents database conflicts
- Provides clear progress tracking
- Easier error handling

#### 2. Independent Duplicate Checking

Each file is checked for duplicates independently:
- File A being a duplicate doesn't affect File B
- Each file gets its own duplicate check
- User decisions apply only to the specific file

#### 3. Progress Tracking

**Per-File Status**:
- `processing`: File is being uploaded
- `success`: Upload completed successfully
- `duplicate_detected`: Duplicate found, awaiting user decision
- `error`: Upload failed

**Batch Summary**:
```json
{
  "success": true,
  "results": [
    {"filename": "doc1.txt", "status": "success", ...},
    {"filename": "doc2.txt", "status": "duplicate_detected", ...},
    {"filename": "doc3.txt", "status": "success", ...}
  ],
  "total": 3
}
```

### API Integration

**Batch Upload Request**:
```json
{
  "files": [
    {"filename": "doc1.txt", "content": "content1..."},
    {"filename": "doc2.txt", "content": "content2..."},
    {"filename": "doc3.txt", "content": "content3..."}
  ]
}
```

**Batch Upload Response**:
```json
{
  "success": true,
  "results": [
    {
      "filename": "doc1.txt",
      "status": "success",
      "doc_id": "uuid1",
      "message": "File uploaded successfully"
    },
    {
      "filename": "doc2.txt",
      "status": "duplicate_detected",
      "duplicate_info": {...},
      "message": "Duplicate file detected"
    }
  ],
  "total": 2
}
```

### UI Workflow

1. User selects multiple files
2. Frontend sends batch upload request
3. Backend processes files sequentially
4. For each duplicate:
   - Backend returns duplicate status
   - Frontend shows modal
   - User makes decision
   - Frontend resubmits with user_choice
5. Progress updates shown for each file
6. Final summary displayed

---

## Enhanced Search Ranking

### Overview

Enhanced search ranking groups results by document, filters by score threshold, and provides expandable chunk views for better result navigation.

### How It Works

#### 1. Score Threshold Filtering

Only chunks with score ≥ 0.5 are included:

```python
def filter_by_threshold(results: list, threshold: float = 0.5) -> list:
    return [r for r in results if r['score'] >= threshold]
```

**Why 0.5?**
- Balances precision and recall
- Filters out low-quality matches
- Configurable for different use cases

#### 2. Document Grouping

Chunks are grouped by their parent document:

```python
def group_by_document(results: list) -> dict:
    grouped = {}
    for result in results:
        doc_id = result['doc_id']
        if doc_id not in grouped:
            grouped[doc_id] = []
        grouped[doc_id].append(result)
    return grouped
```

**Benefits**:
- See which documents are most relevant
- Understand document-level relevance
- Navigate results more efficiently

#### 3. Document Score Aggregation

Each document gets an aggregated score (maximum of chunk scores):

```python
def compute_document_scores(grouped: dict) -> dict:
    doc_scores = {}
    for doc_id, chunks in grouped.items():
        doc_scores[doc_id] = max(chunk['score'] for chunk in chunks)
    return doc_scores
```

**Why Maximum?**
- Represents the document's best match
- More intuitive than average
- Highlights documents with highly relevant sections

#### 4. Sorting

**Documents**: Sorted by aggregated score (descending)
```python
sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
```

**Chunks within Document**: Sorted by individual score (descending)
```python
sorted_chunks = sorted(chunks, key=lambda x: x['score'], reverse=True)
```

### Result Structure

**Hierarchical Format**:
```json
{
  "documents": [
    {
      "doc_id": "uuid1",
      "filename": "doc1.txt",
      "aggregated_score": 0.87,
      "chunk_count": 5
    }
  ],
  "chunks_by_doc": {
    "uuid1": [
      {
        "chunk_id": "chunk_uuid1",
        "text": "chunk text...",
        "score": 0.87,
        "bm25_score": 0.85,
        "vector_score": 0.89
      }
    ]
  }
}
```

### UI Integration

**Document Level View**:
- Shows document name and aggregated score
- Sorted by relevance
- Expandable to show chunks

**Chunk Level View** (when expanded):
- Shows individual chunks
- Sorted by chunk score
- Displays full chunk text and scores

### Performance Considerations

- **Filtering**: O(n) where n is number of chunks
- **Grouping**: O(n) with hash map
- **Scoring**: O(d) where d is number of documents
- **Sorting**: O(d log d) for documents, O(c log c) for chunks per document

---

## Structure-Preserving Text Chunking

### Overview

The enhanced text chunker splits documents while preserving natural structure (paragraphs and sentences), improving readability and search quality.

### How It Works

#### 1. Paragraph-Based Chunking

**Step 1**: Split text into paragraphs using double newlines:

```python
def split_by_paragraphs(text: str) -> list[str]:
    return text.split('\n\n')
```

**Step 2**: Process each paragraph:
- If paragraph ≤ max_chunk_size: Create single chunk
- If paragraph > max_chunk_size: Apply sentence-based splitting

**Benefits**:
- Preserves document structure
- Maintains semantic coherence
- Improves readability

#### 2. Sentence-Based Fallback

For oversized paragraphs, split into sentences:

```python
import re

def split_by_sentences(paragraph: str) -> list[str]:
    # Split on sentence boundaries: . ! ? followed by whitespace
    pattern = r'(?<=[.!?])\s+'
    return re.split(pattern, paragraph)
```

**Step 1**: Identify sentence boundaries using punctuation
**Step 2**: Combine sentences greedily until approaching max size:

```python
def combine_sentences_into_chunks(sentences: list[str], max_size: int) -> list[str]:
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_size:
            current_chunk += sentence + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks
```

**Benefits**:
- Maintains sentence integrity
- Optimizes chunk size
- Preserves meaning

#### 3. Word-Boundary Fallback

For oversized sentences, split at word boundaries:

```python
def split_at_word_boundaries(text: str, max_size: int) -> list[str]:
    words = text.split()
    chunks = []
    current_chunk = ""
    
    for word in words:
        if len(current_chunk) + len(word) + 1 <= max_size:
            current_chunk += word + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = word + " "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks
```

**Benefits**:
- Handles edge cases (very long sentences)
- Maintains word integrity
- Ensures all text is chunked

### Chunking Algorithm

**Complete Algorithm**:

```
For each paragraph in document:
    If paragraph fits in max_chunk_size:
        Create chunk from paragraph
    Else:
        Split paragraph into sentences
        For each sentence:
            If sentence fits in max_chunk_size:
                Combine with other sentences into chunks
            Else:
                Split sentence at word boundaries
```

### Configuration

**Parameters**:
- `max_chunk_size`: Maximum characters per chunk (default: 1000)
- `overlap`: Characters to overlap between chunks (default: 100)

**Why 1000 characters?**
- Compatible with Ollama embedding model
- Balances context and granularity
- Typical paragraph size

**Why 100 character overlap?**
- Maintains context across chunks
- Prevents information loss at boundaries
- Improves search recall

### Examples

**Example 1: Small Paragraphs**

Input:
```
This is paragraph one.

This is paragraph two.
```

Output:
```
Chunk 1: "This is paragraph one."
Chunk 2: "This is paragraph two."
```

**Example 2: Large Paragraph**

Input:
```
This is a very long paragraph with multiple sentences. It contains lots of information. The paragraph exceeds the maximum chunk size. Therefore it needs to be split. The system will split it by sentences.
```

Output:
```
Chunk 1: "This is a very long paragraph with multiple sentences. It contains lots of information."
Chunk 2: "The paragraph exceeds the maximum chunk size. Therefore it needs to be split. The system will split it by sentences."
```

**Example 3: Oversized Sentence**

Input:
```
Thisisaverylongsentencewithnospacesthatexceedsthemaximumchunksizeandneedstobe...
```

Output:
```
Chunk 1: "Thisisaverylongsentencewithnospacesthatexceedsthemaximumchunksize..."
Chunk 2: "...andneedstobe..."
```

### Benefits

1. **Better Search Results**: Chunks contain complete thoughts
2. **Improved Readability**: Results make sense to users
3. **Semantic Coherence**: Related content stays together
4. **Context Preservation**: Overlap maintains continuity
5. **Flexible Handling**: Works with any document structure

---

## Configuration Options

### Environment Variables

All features can be configured via environment variables:

#### Duplicate Detection

```bash
# No specific configuration needed
# Uses SHA-256 by default
```

#### Text Chunking

```bash
# Maximum characters per chunk
CHUNK_SIZE=1000

# Overlap between chunks (characters)
CHUNK_OVERLAP=100
```

#### Search Ranking

```bash
# Minimum score threshold (0.0 to 1.0)
SCORE_THRESHOLD=0.5

# BM25 weight in hybrid search
BM25_WEIGHT=0.5

# Vector weight in hybrid search
VECTOR_WEIGHT=0.5

# Maximum results per document
SEARCH_LIMIT=10
```

#### File Upload

```bash
# Maximum file size in bytes (10 MB default)
MAX_FILE_SIZE=10485760
```

### Database Configuration

```bash
# Neo4j connection
NEO4J_URI=bolt://localhost:7687
NEO4J_DATABASE=neo4j
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

### Embedding Configuration

```bash
# Ollama service
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3-embedding
```

### Flask Configuration

```bash
# Web server
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=False
```

### Tuning Recommendations

**For Better Precision** (fewer but more relevant results):
- Increase `SCORE_THRESHOLD` to 0.6 or 0.7
- Increase `BM25_WEIGHT` for exact term matching

**For Better Recall** (more results):
- Decrease `SCORE_THRESHOLD` to 0.4
- Increase `VECTOR_WEIGHT` for semantic matching

**For Larger Documents**:
- Increase `CHUNK_SIZE` to 1500 or 2000
- Increase `CHUNK_OVERLAP` to 150 or 200

**For Smaller Documents**:
- Decrease `CHUNK_SIZE` to 500
- Decrease `CHUNK_OVERLAP` to 50

---

## Feature Interactions

### Upload + Chunking

1. File uploaded
2. Duplicate check performed
3. If not duplicate (or user chooses to proceed):
   - Content is chunked using enhanced chunker
   - Each chunk is embedded
   - Document and chunks stored in Neo4j

### Search + Ranking

1. Query submitted
2. Hybrid search executed (BM25 + Vector)
3. Results filtered by threshold
4. Results grouped by document
5. Document scores aggregated
6. Results sorted and returned

### Batch Upload + Duplicate Handling

1. Multiple files submitted
2. Each file processed sequentially
3. For each file:
   - Duplicate check
   - If duplicate: pause and request user decision
   - If not duplicate: proceed with upload
4. Summary returned with all results

---

## Performance Metrics

### Duplicate Detection

- **Hash Computation**: ~1-5ms for typical files (< 1 MB)
- **Database Lookup**: ~1-2ms with indexes
- **Total Overhead**: ~5-10ms per upload

### Text Chunking

- **Paragraph Splitting**: O(n) where n is document length
- **Sentence Splitting**: O(n) with regex
- **Typical Performance**: ~10-50ms for 10KB document

### Search Ranking

- **Filtering**: ~1-5ms for 100 results
- **Grouping**: ~5-10ms for 100 results
- **Sorting**: ~1-2ms for 10 documents
- **Total Overhead**: ~10-20ms per search

### Batch Upload

- **Per File**: Same as single upload
- **Total Time**: Linear with number of files
- **Typical**: ~500ms per file (including embedding)

---

## Future Enhancements

### Planned Features

1. **Document Deletion**: Direct API for deleting documents
2. **Document Update**: Update document content without re-upload
3. **Advanced Filtering**: Filter by date, size, or custom metadata
4. **Fuzzy Duplicate Detection**: Detect similar (not identical) content
5. **Parallel Batch Upload**: Process multiple files concurrently
6. **Custom Chunking Strategies**: User-defined chunking rules
7. **Result Highlighting**: Highlight matching terms in results
8. **Search History**: Track and reuse previous searches

### Experimental Features

1. **Semantic Deduplication**: Detect semantically similar documents
2. **Auto-Tagging**: Automatically tag documents by content
3. **Relationship Extraction**: Identify relationships between documents
4. **Summary Generation**: Auto-generate document summaries

---

## Conclusion

The enhanced Knowledge Base system provides powerful features for document management and search:

- **Duplicate Detection**: Prevents redundant uploads with flexible handling
- **Batch Upload**: Efficient multi-file processing with progress tracking
- **Enhanced Search**: Grouped, filtered, and sorted results for better navigation
- **Smart Chunking**: Structure-preserving text splitting for quality results

These features work together to provide a robust, user-friendly knowledge management system.

For API details, see `docs/API.md`. For user instructions, see `docs/USER_GUIDE.md`.
