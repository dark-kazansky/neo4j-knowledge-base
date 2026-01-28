# Knowledge Base User Guide

## Table of Contents

1. [Introduction](#introduction)
2. [Getting Started](#getting-started)
3. [Uploading Documents](#uploading-documents)
4. [Handling Duplicates](#handling-duplicates)
5. [Batch Uploads](#batch-uploads)
6. [Searching Documents](#searching-documents)
7. [Understanding Search Results](#understanding-search-results)
8. [Tips and Best Practices](#tips-and-best-practices)
9. [Troubleshooting](#troubleshooting)

## Introduction

The Knowledge Base system is a powerful tool for storing, organizing, and searching through your text documents. It uses advanced hybrid search technology that combines traditional text matching with semantic understanding to help you find the most relevant information quickly.

### Key Features

- **Smart Document Upload**: Upload single or multiple text files with automatic duplicate detection
- **Duplicate Handling**: Choose how to handle duplicate files (skip, replace, or keep both)
- **Intelligent Chunking**: Documents are automatically split into manageable chunks while preserving structure
- **Hybrid Search**: Combines keyword matching (BM25) with semantic similarity (vector search)
- **Grouped Results**: Search results are organized by document for easy navigation
- **Relevance Filtering**: Only shows results above a quality threshold (50% relevance)

## Getting Started

### Accessing the System

1. Open your web browser
2. Navigate to: `http://localhost:5000`
3. You'll see the Knowledge Base interface with two main sections:
   - **Upload Documents** (top section)
   - **Search Documents** (bottom section)

### System Requirements

- Modern web browser (Chrome, Firefox, Safari, or Edge)
- Internet connection (for initial page load)
- Text files in `.txt` format for uploading

## Uploading Documents

### Single File Upload

1. **Select a File**:
   - Click the "Choose File" button
   - Browse to your `.txt` file
   - Select the file and click "Open"

2. **Upload the File**:
   - Click the "Upload" button
   - Wait for the processing to complete
   - You'll see a success message with:
     - Document name
     - Number of chunks created
     - Upload confirmation

3. **What Happens During Upload**:
   - The system computes a unique fingerprint (hash) of your file
   - Checks for duplicate files
   - Splits the document into chunks (preserving paragraphs and sentences)
   - Generates semantic embeddings for each chunk
   - Stores everything in the database

### File Requirements

- **Format**: Only `.txt` (plain text) files are supported
- **Size**: Maximum 10 MB per file
- **Content**: File must contain text (not empty)
- **Encoding**: UTF-8 encoding recommended

### Upload Progress

During upload, you'll see status messages:
- "Processing..." - File is being uploaded and processed
- "Success!" - Upload completed successfully
- "Error" - Something went wrong (see error message for details)

## Handling Duplicates

The system automatically detects duplicate files to keep your knowledge base clean and organized.

### Types of Duplicates

1. **Filename Duplicate**: A file with the same name already exists
2. **Content Duplicate**: A file with identical content already exists (even if the name is different)
3. **Both**: Same filename AND same content

### Duplicate Detection

When you upload a file that already exists, you'll see a modal dialog with:
- The filename that's duplicated
- The type of duplicate detected
- Three options for handling it

### Handling Options

#### 1. Skip
- **What it does**: Cancels the upload and keeps the existing file
- **When to use**: When you realize you've already uploaded this file
- **Result**: No changes to your knowledge base

#### 2. Replace
- **What it does**: Deletes the old file and uploads the new one
- **When to use**: When you have an updated version of the document
- **Result**: Old file is removed, new file takes its place
- **Warning**: This permanently deletes the old file and all its data

#### 3. Keep Both
- **What it does**: Uploads the new file with a modified filename
- **When to use**: When you want to keep both versions
- **Result**: Both files exist in the system
- **Filename format**: `original_name_YYYYMMDD_HHMMSS.txt`
  - Example: `report.txt` becomes `report_20240115_143022.txt`

### Example Scenario

**Scenario**: You upload `quarterly_report.txt` on Monday. On Friday, you update the report and try to upload it again.

**What happens**:
1. System detects both filename and content duplicates
2. Modal appears asking how to handle it
3. You choose "Replace" because you want the latest version
4. Old report is deleted, new report is uploaded
5. Success message confirms the replacement

## Batch Uploads

Upload multiple files at once to save time.

### How to Batch Upload

1. **Select Multiple Files**:
   - Click "Choose File" button
   - Hold `Ctrl` (Windows/Linux) or `Cmd` (Mac) while clicking files
   - Or click and drag to select multiple files
   - Click "Open"

2. **Upload All Files**:
   - Click the "Upload" button
   - Files are processed one at a time
   - Progress is shown for each file

3. **Monitor Progress**:
   - Each file shows its own status
   - Files are processed sequentially
   - If a duplicate is detected, you'll be prompted for that specific file

### Batch Upload Behavior

- **Sequential Processing**: Files are uploaded one after another
- **Independent Checking**: Each file is checked for duplicates separately
- **Pause on Duplicate**: If a duplicate is found, processing pauses for your decision
- **Continue After Resolution**: After handling a duplicate, remaining files continue processing
- **Summary**: At the end, you'll see a summary of all uploads

### Example Batch Upload

**Files selected**: `doc1.txt`, `doc2.txt`, `doc3.txt`

**Process**:
1. `doc1.txt` - Uploads successfully ✓
2. `doc2.txt` - Duplicate detected! (You choose "Skip")
3. `doc3.txt` - Uploads successfully ✓

**Result**: 2 files uploaded, 1 skipped

## Searching Documents

### Basic Search

1. **Enter Your Query**:
   - Type your search terms in the search box
   - Be specific for better results
   - Use natural language (e.g., "machine learning algorithms")

2. **Execute Search**:
   - Click the "Search" button or press Enter
   - Wait for results to load
   - Results appear grouped by document

### Search Technology

The system uses **hybrid search** combining two approaches:

1. **BM25 (Text Matching)**:
   - Finds documents containing your exact keywords
   - Good for specific terms and names
   - Example: Searching "Python" finds documents mentioning "Python"

2. **Vector Similarity (Semantic Search)**:
   - Understands the meaning of your query
   - Finds conceptually related content
   - Example: Searching "ML" might find documents about "machine learning"

### Search Tips

**For Best Results**:
- Use 2-5 words in your query
- Be specific rather than generic
- Use key terms from your domain
- Try different phrasings if you don't find what you need

**Examples of Good Queries**:
- "neural network training" (specific technical terms)
- "customer feedback analysis" (clear topic)
- "quarterly sales report Q3" (specific document reference)

**Examples of Poor Queries**:
- "the" (too generic)
- "stuff about things" (too vague)
- Single letters like "a" (not meaningful)

## Understanding Search Results

### Result Structure

Search results are organized in a two-level hierarchy:

```
📄 Document 1 (Score: 0.87) ▼
   └─ Chunk 1 (Score: 0.87): "Text content..."
   └─ Chunk 2 (Score: 0.81): "More text..."

📄 Document 2 (Score: 0.72) ▼
   └─ Chunk 1 (Score: 0.72): "Text content..."
```

### Document Level

**What you see**:
- 📄 Document icon
- Document filename
- Aggregated score (0.0 to 1.0)
- Expand/collapse arrow (▶/▼)
- Number of matching chunks

**Aggregated Score**:
- The highest score among all chunks in the document
- Indicates the document's overall relevance
- Documents are sorted by this score (highest first)

### Chunk Level

When you expand a document, you see individual chunks:

**What you see**:
- Chunk number (position in the document)
- Chunk text (excerpt from the document)
- Individual score (0.0 to 1.0)
- BM25 score (text matching component)
- Vector score (semantic similarity component)

**Chunk Score**:
- Combined relevance score
- Chunks are sorted by score within each document
- Higher scores = more relevant to your query

### Score Interpretation

| Score Range | Meaning |
|-------------|---------|
| 0.8 - 1.0 | Highly relevant - Excellent match |
| 0.7 - 0.8 | Very relevant - Strong match |
| 0.6 - 0.7 | Relevant - Good match |
| 0.5 - 0.6 | Somewhat relevant - Acceptable match |
| Below 0.5 | Not shown (filtered out) |

### Expanding and Collapsing Results

**To expand a document**:
- Click anywhere on the document header
- The arrow changes from ▶ to ▼
- Chunks appear below the document

**To collapse a document**:
- Click the document header again
- The arrow changes from ▼ to ▶
- Chunks are hidden

**Tip**: Expand documents with high scores first to find the most relevant content quickly.

### No Results

If your search returns no results:
- No documents scored above the 0.5 threshold
- Try different search terms
- Check if documents have been uploaded
- Make your query more general

## Tips and Best Practices

### Document Organization

1. **Use Descriptive Filenames**:
   - Good: `2024_Q1_Sales_Report.txt`
   - Bad: `report.txt`, `doc1.txt`

2. **Keep Documents Focused**:
   - One topic per document works best
   - Avoid mixing unrelated content

3. **Update Rather Than Duplicate**:
   - Use "Replace" when uploading updated versions
   - Avoid keeping multiple versions unless necessary

### Search Strategies

1. **Start Broad, Then Narrow**:
   - First search: "sales reports"
   - If too many results: "sales reports Q1 2024"

2. **Use Domain-Specific Terms**:
   - Technical documents: Use technical terms
   - Business documents: Use business terminology

3. **Try Synonyms**:
   - If "automobile" doesn't work, try "car" or "vehicle"

4. **Check Multiple Documents**:
   - Relevant information might be in several documents
   - Expand top 3-5 results to compare

### Performance Tips

1. **File Size**:
   - Smaller files (< 1 MB) process faster
   - Split very large documents if possible

2. **Batch Uploads**:
   - Upload related documents together
   - Easier to track what's been uploaded

3. **Regular Maintenance**:
   - Remove outdated documents
   - Replace old versions with updates

## Troubleshooting

### Upload Issues

**Problem**: "Only text files are supported"
- **Solution**: Ensure your file has a `.txt` extension
- Convert other formats (PDF, Word) to plain text first

**Problem**: "File is empty"
- **Solution**: Check that your file contains text
- Open the file in a text editor to verify content

**Problem**: "File size exceeds maximum"
- **Solution**: File is larger than 10 MB
- Split the file into smaller parts
- Remove unnecessary content

**Problem**: Upload button doesn't work
- **Solution**: Ensure you've selected a file first
- Check browser console for errors
- Try refreshing the page

### Duplicate Issues

**Problem**: Duplicate detected but I don't see the old file
- **Explanation**: The old file exists in the database
- **Solution**: Use "Replace" to update it, or "Keep Both" to have both versions

**Problem**: Keep Both creates weird filename
- **Explanation**: Timestamp is added to ensure uniqueness
- **Format**: `filename_YYYYMMDD_HHMMSS.txt`
- **Solution**: This is normal behavior; you can rename later if needed

### Search Issues

**Problem**: No results found
- **Check**: Are documents uploaded?
- **Try**: More general search terms
- **Try**: Different keywords or synonyms

**Problem**: Too many irrelevant results
- **Solution**: Use more specific search terms
- **Solution**: Add more keywords to narrow down
- **Note**: Results below 50% relevance are automatically filtered

**Problem**: Expected document not in results
- **Check**: Document might be below 50% relevance threshold
- **Try**: Search terms that match the document's content more closely
- **Check**: Verify the document was uploaded successfully

### General Issues

**Problem**: Page won't load
- **Check**: Is the server running?
- **Check**: Are you using the correct URL (http://localhost:5000)?
- **Try**: Refresh the page
- **Try**: Clear browser cache

**Problem**: Slow performance
- **Cause**: Large files or many simultaneous uploads
- **Solution**: Upload smaller files
- **Solution**: Wait for current operations to complete

**Problem**: Error messages
- **Read**: Error message carefully for specific issue
- **Check**: Server logs for detailed information
- **Try**: Refresh page and try again
- **Contact**: System administrator if problem persists

## Advanced Features

### Understanding Chunking

Documents are automatically split into chunks:
- **Paragraph-based**: Preserves natural document structure
- **Sentence-based**: For large paragraphs
- **Word-based**: For very long sentences
- **Size**: Maximum 1000 characters per chunk
- **Overlap**: 100 characters overlap between chunks for context

**Why chunking matters**:
- Enables precise search results
- Shows exact relevant passages
- Improves search performance
- Maintains context with overlap

### Score Components

Each search result has three scores:

1. **Combined Score** (main score):
   - Weighted average of BM25 and vector scores
   - Default: 50% BM25 + 50% vector
   - This is what you see at the document level

2. **BM25 Score**:
   - Traditional keyword matching
   - Higher when query terms appear frequently
   - Good for exact term matches

3. **Vector Score**:
   - Semantic similarity
   - Higher when meaning is similar
   - Good for conceptual matches

**Example**:
- Query: "machine learning"
- Chunk: "ML algorithms and neural networks"
- BM25: 0.3 (no exact match for "machine learning")
- Vector: 0.9 (high semantic similarity)
- Combined: 0.6 (average)

## Getting Help

### Resources

- **API Documentation**: See `docs/API.md` for technical details
- **README**: See main `README.md` for setup and configuration
- **System Logs**: Check server console for detailed error messages

### Common Questions

**Q: Can I upload PDF or Word documents?**
A: No, only `.txt` files are supported. Convert other formats to plain text first.

**Q: How many documents can I upload?**
A: No hard limit, but performance may degrade with thousands of documents.

**Q: Can I delete documents?**
A: Currently, deletion is only available through the "Replace" option when uploading a duplicate.

**Q: How accurate is the search?**
A: Very accurate for well-written queries. The hybrid approach combines keyword and semantic matching for best results.

**Q: Can I search within a specific document?**
A: Not directly, but you can include the document name in your query (e.g., "sales report Q1 revenue").

**Q: What happens to my data?**
A: Data is stored in a Neo4j database. Consult your system administrator about backup and retention policies.

## Conclusion

The Knowledge Base system is designed to make document management and search simple and effective. By following this guide, you should be able to:

- ✓ Upload documents efficiently
- ✓ Handle duplicates appropriately
- ✓ Search effectively using hybrid search
- ✓ Understand and navigate search results
- ✓ Troubleshoot common issues

For technical details, API usage, or advanced configuration, refer to the other documentation files in the `docs/` directory.

Happy searching! 🔍
