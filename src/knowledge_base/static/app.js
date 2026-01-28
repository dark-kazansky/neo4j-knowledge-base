// Knowledge Base System - Frontend JavaScript

// DOM Elements
const uploadForm = document.getElementById('uploadForm');
const fileInput = document.getElementById('fileInput');
const fileLabel = document.querySelector('.file-label .file-text');
const uploadStatus = document.getElementById('uploadStatus');
const uploadButton = document.getElementById('uploadButton');
const uploadProgress = document.getElementById('uploadProgress');
const progressList = document.getElementById('progressList');
const uploadSummary = document.getElementById('uploadSummary');

const searchForm = document.getElementById('searchForm');
const searchInput = document.getElementById('searchInput');
const searchStatus = document.getElementById('searchStatus');
const resultsContainer = document.getElementById('resultsContainer');

const duplicateModal = document.getElementById('duplicateModal');
const duplicateMessage = document.getElementById('duplicateMessage');
const duplicateType = document.getElementById('duplicateType');

// Global state for duplicate handling
let currentDuplicateFile = null;
let duplicateResolveCallback = null;
let applyToAllChoice = null; // Store "apply to all" choice

// Update file label when file is selected
fileInput.addEventListener('change', (e) => {
    const fileCount = e.target.files.length;
    if (fileCount === 0) {
        fileLabel.textContent = 'Choose text file(s)...';
    } else if (fileCount === 1) {
        fileLabel.textContent = e.target.files[0].name;
    } else {
        fileLabel.textContent = `${fileCount} files selected`;
    }
});

// Handle file upload
uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const files = Array.from(fileInput.files);
    
    // Validate files
    if (files.length === 0) {
        showStatus(uploadStatus, 'Please select at least one file', 'error');
        return;
    }
    
    // Validate file types
    for (const file of files) {
        if (!file.name.endsWith('.txt')) {
            showStatus(uploadStatus, `Only text files (.txt) are supported. Invalid file: ${file.name}`, 'error');
            return;
        }
        
        if (file.size === 0) {
            showStatus(uploadStatus, `File is empty: ${file.name}`, 'error');
            return;
        }
    }
    
    // Start batch upload
    try {
        await uploadFiles(files);
    } catch (error) {
        showStatus(uploadStatus, `Upload failed: ${error.message}`, 'error');
    }
});

// Upload multiple files with detailed progress tracking (one at a time)
async function uploadFiles(files) {
    // Show progress container
    uploadProgress.style.display = 'block';
    progressList.innerHTML = '';
    uploadSummary.style.display = 'none';
    uploadStatus.style.display = 'none';
    
    // Reset "apply to all" choice
    applyToAllChoice = null;
    
    // Disable upload button during processing
    uploadButton.disabled = true;
    uploadButton.textContent = 'Uploading...';
    
    const results = {
        success: 0,
        failed: 0,
        skipped: 0,
        total: files.length
    };
    
    // Phase 1: Read all files and check for duplicates
    const fileData = [];
    const userChoices = {};
    
    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const progressId = `progress-${i}`;
        
        // Create progress item
        createProgressItem(progressId, file.name, i + 1, files.length);
        
        try {
            // Update status to reading
            updateProgressStatus(progressId, 'processing', '📖 Reading file...');
            
            // Read file content
            const content = await readFileContent(file);
            
            // Validate content
            if (!content.trim()) {
                updateProgressStatus(progressId, 'error', 'File content is empty');
                results.failed++;
                continue;
            }
            
            fileData.push({
                index: i,
                progressId,
                filename: file.name,
                content
            });
            
            updateProgressStatus(progressId, 'processing', '✓ File read successfully');
            
        } catch (error) {
            updateProgressStatus(progressId, 'error', `Failed to read file: ${error.message}`);
            results.failed++;
        }
    }
    
    // Phase 2: Check for duplicates and get user choices
    for (const data of fileData) {
        try {
            updateProgressStatus(data.progressId, 'processing', '🔍 Checking for duplicates...');
            
            // Check for duplicate
            const result = await uploadSingleFile(data.filename, data.content);
            
            if (result.status === 'duplicate_detected') {
                // Check if we have an "apply to all" choice
                if (applyToAllChoice) {
                    userChoices[data.filename] = applyToAllChoice;
                    updateProgressStatus(data.progressId, 'processing', `✓ Applying choice: ${applyToAllChoice}`);
                } else {
                    // Show duplicate modal and wait for user choice
                    updateProgressStatus(data.progressId, 'waiting', '⏸️ Waiting for duplicate resolution...');
                    
                    const userChoice = await showDuplicateModal(data.filename, result.duplicate_info, fileData.length > 1);
                    userChoices[data.filename] = userChoice;
                    
                    updateProgressStatus(data.progressId, 'processing', `✓ User selected: ${userChoice}`);
                }
            } else if (result.status === 'success') {
                // No duplicate
                updateProgressStatus(data.progressId, 'processing', '✓ No duplicate found');
            } else {
                // Error during duplicate check
                updateProgressStatus(data.progressId, 'error', result.message || 'Duplicate check failed');
                results.failed++;
                data.skip = true;
            }
            
        } catch (error) {
            updateProgressStatus(data.progressId, 'error', `Duplicate check failed: ${error.message}`);
            results.failed++;
            data.skip = true;
        }
    }
    
    // Phase 3: Upload files one at a time with detailed progress
    for (const data of fileData) {
        if (data.skip) continue;
        
        const userChoice = userChoices[data.filename];
        
        // Handle skip choice
        if (userChoice === 'skip') {
            updateProgressStatus(data.progressId, 'skipped', '⏭️ Skipped (duplicate)');
            results.skipped++;
            continue;
        }
        
        try {
            // Upload single file with detailed progress tracking
            await uploadSingleFileWithProgress(data.filename, data.content, userChoice, data.progressId);
            results.success++;
            
        } catch (error) {
            updateProgressStatus(data.progressId, 'error', `❌ Upload failed: ${error.message}`);
            results.failed++;
        }
    }
    
    // Show summary
    showUploadSummary(results);
    
    // Re-enable upload button
    uploadButton.disabled = false;
    uploadButton.textContent = 'Upload';
    
    // Reset form if all successful
    if (results.success === results.total) {
        uploadForm.reset();
        fileLabel.textContent = 'Choose text file(s)...';
    }
}

// Upload single file with detailed progress tracking (two-phase: upload + embeddings)
async function uploadSingleFileWithProgress(filename, content, userChoice, progressId) {
    try {
        // Step 1: Validate
        updateProgressStatus(progressId, 'processing', '✓ Validating...');
        await delay(100);
        
        // Step 2: Prepare upload
        updateProgressStatus(progressId, 'processing', '📦 Preparing upload...');
        
        const body = {
            filename: filename,
            content: content
        };
        
        if (userChoice) {
            body.user_choice = userChoice;
        }
        
        // Step 3: Fast upload (without embeddings)
        updateProgressStatus(progressId, 'processing', '⬆️ Uploading to server (fast)...');
        
        const uploadResponse = await fetch('/api/upload', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(body)
        });
        
        if (!uploadResponse.ok) {
            throw new Error(`HTTP ${uploadResponse.status}: ${uploadResponse.statusText}`);
        }
        
        const uploadData = await uploadResponse.json();
        
        if (!uploadData.success) {
            throw new Error(uploadData.error || 'Upload failed');
        }
        
        // Step 4: Upload complete, now generate embeddings
        const uploadTime = uploadData.processing_time ? ` (${uploadData.processing_time.toFixed(2)}s)` : '';
        const chunkInfo = uploadData.chunk_count ? ` (${uploadData.chunk_count} chunks)` : '';
        updateProgressStatus(progressId, 'processing', `✅ Upload complete${chunkInfo}${uploadTime} - Generating embeddings...`);
        
        // Step 5: Generate embeddings in background
        if (uploadData.embeddings_pending && uploadData.document_id) {
            updateProgressStatus(progressId, 'processing', '🔮 Generating embeddings...');
            
            const embeddingResponse = await fetch('/api/embeddings/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    document_id: uploadData.document_id
                })
            });
            
            if (!embeddingResponse.ok) {
                // Embeddings failed, but upload succeeded
                updateProgressStatus(progressId, 'success', `✅ Uploaded${chunkInfo}${uploadTime} (⚠️ embeddings failed)`);
                return;
            }
            
            const embeddingData = await embeddingResponse.json();
            
            if (embeddingData.success) {
                const embeddingTime = embeddingData.processing_time ? ` (${embeddingData.processing_time.toFixed(2)}s)` : '';
                const totalTime = (uploadData.processing_time || 0) + (embeddingData.processing_time || 0);
                updateProgressStatus(progressId, 'success', `✅ Complete${chunkInfo} - Upload: ${uploadData.processing_time.toFixed(2)}s, Embeddings: ${embeddingData.processing_time.toFixed(2)}s, Total: ${totalTime.toFixed(2)}s`);
            } else {
                updateProgressStatus(progressId, 'success', `✅ Uploaded${chunkInfo}${uploadTime} (⚠️ embeddings failed)`);
            }
        } else {
            // No embeddings needed
            updateProgressStatus(progressId, 'success', `✅ ${uploadData.message || 'Uploaded successfully'}${chunkInfo}${uploadTime}`);
        }
        
    } catch (error) {
        throw error;
    }
}

// Helper function for delays
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// Create progress item in the list
function createProgressItem(id, filename, current, total) {
    const item = document.createElement('div');
    item.id = id;
    item.className = 'progress-item';
    item.innerHTML = `
        <div class="progress-header">
            <span class="progress-filename">${escapeHtml(filename)}</span>
            <span class="progress-number">${current}/${total}</span>
        </div>
        <div class="progress-status">
            <span class="status-icon">⏳</span>
            <span class="status-text">Queued</span>
        </div>
    `;
    progressList.appendChild(item);
}

// Update progress item status
function updateProgressStatus(id, status, message) {
    const item = document.getElementById(id);
    if (!item) return;
    
    const statusElement = item.querySelector('.progress-status');
    const iconMap = {
        'processing': '⏳',
        'success': '✅',
        'error': '❌',
        'skipped': '⏭️',
        'waiting': '⏸️'
    };
    
    const classMap = {
        'processing': 'status-processing',
        'success': 'status-success',
        'error': 'status-error',
        'skipped': 'status-skipped',
        'waiting': 'status-waiting'
    };
    
    statusElement.innerHTML = `
        <span class="status-icon">${iconMap[status] || '⏳'}</span>
        <span class="status-text">${escapeHtml(message)}</span>
    `;
    statusElement.className = `progress-status ${classMap[status] || ''}`;
}

// Show upload summary
function showUploadSummary(results) {
    uploadSummary.style.display = 'block';
    uploadSummary.innerHTML = `
        <h4>Upload Complete</h4>
        <div class="summary-stats">
            <div class="stat-item stat-success">
                <span class="stat-icon">✅</span>
                <span class="stat-label">Successful:</span>
                <span class="stat-value">${results.success}</span>
            </div>
            <div class="stat-item stat-error">
                <span class="stat-icon">❌</span>
                <span class="stat-label">Failed:</span>
                <span class="stat-value">${results.failed}</span>
            </div>
            <div class="stat-item stat-skipped">
                <span class="stat-icon">⏭️</span>
                <span class="stat-label">Skipped:</span>
                <span class="stat-value">${results.skipped}</span>
            </div>
            <div class="stat-item stat-total">
                <span class="stat-icon">📊</span>
                <span class="stat-label">Total:</span>
                <span class="stat-value">${results.total}</span>
            </div>
        </div>
    `;
}

// Show duplicate resolution modal
function showDuplicateModal(filename, duplicateInfo, showApplyToAll = false) {
    return new Promise((resolve) => {
        currentDuplicateFile = filename;
        duplicateResolveCallback = resolve;
        
        // Set modal content
        duplicateMessage.textContent = `File "${filename}" already exists in the knowledge base.`;
        
        const types = [];
        if (duplicateInfo.filename_duplicate) types.push('filename match');
        if (duplicateInfo.content_duplicate) types.push('content match');
        duplicateType.textContent = `Duplicate type: ${types.join(', ')}`;
        
        // Show/hide "Apply to All" checkbox based on whether we have multiple files
        const applyToAllContainer = document.getElementById('applyToAllContainer');
        const applyToAllCheckbox = document.getElementById('applyToAllCheckbox');
        if (showApplyToAll) {
            applyToAllContainer.style.display = 'block';
            applyToAllCheckbox.checked = false; // Reset checkbox
        } else {
            applyToAllContainer.style.display = 'none';
        }
        
        // Show modal
        duplicateModal.style.display = 'flex';
    });
}

// Handle duplicate choice
function handleDuplicateChoice(choice) {
    // Check if "Apply to All" is checked
    const applyToAllCheckbox = document.getElementById('applyToAllCheckbox');
    if (applyToAllCheckbox && applyToAllCheckbox.checked) {
        applyToAllChoice = choice;
    }
    
    // Hide modal
    duplicateModal.style.display = 'none';
    
    // Resolve promise with user choice
    if (duplicateResolveCallback) {
        duplicateResolveCallback(choice);
        duplicateResolveCallback = null;
    }
    
    currentDuplicateFile = null;
}

// Upload single file to server
async function uploadSingleFile(filename, content, userChoice = null) {
    try {
        const body = {
            filename: filename,
            content: content
        };
        
        if (userChoice) {
            body.user_choice = userChoice;
        }
        
        const response = await fetch('/api/upload', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(body)
        });
        
        const data = await response.json();
        
        if (response.status === 409) {
            // Duplicate detected
            return {
                status: 'duplicate_detected',
                duplicate_info: data.duplicate_info,
                message: data.message
            };
        }
        
        if (!response.ok) {
            return {
                status: 'error',
                message: data.error || 'Upload failed'
            };
        }
        
        if (data.success) {
            return {
                status: 'success',
                message: data.message || 'Uploaded successfully',
                doc_id: data.document_id
            };
        } else {
            return {
                status: 'error',
                message: data.error || 'Upload failed'
            };
        }
        
    } catch (error) {
        return {
            status: 'error',
            message: error.message
        };
    }
}

// Handle search
searchForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const query = searchInput.value.trim();
    
    // Validate query
    if (!query) {
        showStatus(searchStatus, 'Please enter a search query', 'error');
        return;
    }
    
    try {
        showStatus(searchStatus, 'Searching...', 'info');
        await performSearch(query);
    } catch (error) {
        showStatus(searchStatus, `Search failed: ${error.message}`, 'error');
    }
});

// Read file content as text
function readFileContent(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        
        reader.onload = (e) => {
            resolve(e.target.result);
        };
        
        reader.onerror = () => {
            reject(new Error('Failed to read file'));
        };
        
        reader.readAsText(file);
    });
}

// Perform search
async function performSearch(query) {
    try {
        const response = await fetch('/api/search', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Search failed');
        }
        
        // Check if we have grouped results (enhanced search)
        if (data.documents && data.chunks_by_doc) {
            // Display grouped results
            displayGroupedResults(data.documents, data.chunks_by_doc, query);
            
            // Update status
            if (data.documents.length === 0) {
                showStatus(searchStatus, 'No matching results found', 'info');
            } else {
                const totalChunks = Object.values(data.chunks_by_doc).reduce((sum, chunks) => sum + chunks.length, 0);
                showStatus(searchStatus, `Found ${data.documents.length} document(s) with ${totalChunks} matching chunk(s)`, 'success');
            }
        } else if (data.results) {
            // Display regular results (fallback)
            displayResults(data.results, query);
            
            // Update status
            if (data.results.length === 0) {
                showStatus(searchStatus, 'No matching results found', 'info');
            } else {
                showStatus(searchStatus, `Found ${data.results.length} result(s)`, 'success');
            }
        }
        
    } catch (error) {
        throw error;
    }
}

// Display grouped search results (enhanced)
function displayGroupedResults(documents, chunksByDoc, query) {
    // Clear previous results
    resultsContainer.innerHTML = '';
    
    if (documents.length === 0) {
        resultsContainer.innerHTML = `
            <div class="no-results">
                <div class="no-results-icon">🔍</div>
                <p>No matching results found for "${escapeHtml(query)}"</p>
                <p style="font-size: 0.9rem; margin-top: 10px; color: #999;">
                    Try different keywords or upload more documents
                </p>
            </div>
        `;
        return;
    }
    
    // Add results header
    const header = document.createElement('div');
    header.className = 'results-header';
    const totalChunks = Object.values(chunksByDoc).reduce((sum, chunks) => sum + chunks.length, 0);
    header.innerHTML = `
        <h3>Search Results</h3>
        <p class="results-count">Found ${documents.length} document(s) with ${totalChunks} matching chunk(s) for "${escapeHtml(query)}"</p>
        <p class="results-hint">Click on a document to expand and view matching chunks</p>
    `;
    resultsContainer.appendChild(header);
    
    // Add document groups
    documents.forEach((doc) => {
        const group = createDocumentGroup(doc, chunksByDoc[doc.doc_id] || []);
        resultsContainer.appendChild(group);
    });
}

// Create a document group element
function createDocumentGroup(doc, chunks) {
    const group = document.createElement('div');
    group.className = 'document-group';
    group.setAttribute('data-doc-id', doc.doc_id);
    
    const scoreDisplay = doc.aggregated_score.toFixed(2);
    
    group.innerHTML = `
        <div class="document-header" onclick="toggleExpand('${doc.doc_id}')">
            <div class="document-info">
                <span class="document-icon">📄</span>
                <span class="document-name">${escapeHtml(doc.filename)}</span>
                <span class="chunk-count-badge">${chunks.length} chunk${chunks.length !== 1 ? 's' : ''}</span>
            </div>
            <div class="document-meta">
                <span class="document-score">Score: ${scoreDisplay}</span>
                <span class="expand-icon" id="icon-${doc.doc_id}">▶</span>
            </div>
        </div>
        <div class="chunks-container" id="chunks-${doc.doc_id}" style="display: none;">
            ${chunks.map((chunk, index) => createChunkCard(chunk, index + 1)).join('')}
        </div>
    `;
    
    return group;
}

// Create a chunk card element
function createChunkCard(chunk, rank) {
    const scoreDisplay = chunk.score.toFixed(2);
    const bm25Display = chunk.bm25_score !== null ? chunk.bm25_score.toFixed(3) : 'N/A';
    const vectorDisplay = chunk.vector_score !== null ? chunk.vector_score.toFixed(3) : 'N/A';
    
    return `
        <div class="chunk-card">
            <div class="chunk-header">
                <span class="chunk-rank">#${rank}</span>
                <span class="chunk-score">Score: ${scoreDisplay}</span>
            </div>
            <div class="chunk-text">${escapeHtml(chunk.text)}</div>
            <div class="chunk-scores-detail">
                <div class="score-detail">
                    <span class="score-label">BM25:</span>
                    <span>${bm25Display}</span>
                </div>
                <div class="score-detail">
                    <span class="score-label">Vector:</span>
                    <span>${vectorDisplay}</span>
                </div>
                <div class="score-detail">
                    <span class="score-label">Position:</span>
                    <span>#${chunk.chunk_number}</span>
                </div>
            </div>
        </div>
    `;
}

// Toggle document expansion
function toggleExpand(docId) {
    const container = document.getElementById(`chunks-${docId}`);
    const icon = document.getElementById(`icon-${docId}`);
    
    if (!container || !icon) return;
    
    if (container.style.display === 'none') {
        container.style.display = 'block';
        icon.textContent = '▼';
        icon.classList.add('expanded');
    } else {
        container.style.display = 'none';
        icon.textContent = '▶';
        icon.classList.remove('expanded');
    }
}

// Display search results
function displayResults(results, query) {
    // Clear previous results
    resultsContainer.innerHTML = '';
    
    if (results.length === 0) {
        resultsContainer.innerHTML = `
            <div class="no-results">
                <div class="no-results-icon">🔍</div>
                <p>No matching results found for "${escapeHtml(query)}"</p>
                <p style="font-size: 0.9rem; margin-top: 10px; color: #999;">
                    Try different keywords or upload more documents
                </p>
            </div>
        `;
        return;
    }
    
    // Add results header
    const header = document.createElement('div');
    header.className = 'results-header';
    header.innerHTML = `
        <h3>Search Results</h3>
        <p class="results-count">Found ${results.length} matching chunk(s) for "${escapeHtml(query)}"</p>
    `;
    resultsContainer.appendChild(header);
    
    // Add result cards
    results.forEach((result, index) => {
        const card = createResultCard(result, index + 1);
        resultsContainer.appendChild(card);
    });
}

// Create a result card element
function createResultCard(result, rank) {
    const card = document.createElement('div');
    card.className = 'result-card';
    
    // Format scores
    const scoreDisplay = result.score.toFixed(2);
    const bm25Display = result.bm25_score !== null ? result.bm25_score.toFixed(3) : 'N/A';
    const vectorDisplay = result.vector_score !== null ? result.vector_score.toFixed(3) : 'N/A';
    
    card.innerHTML = `
        <div class="result-header">
            <div class="result-meta">
                <span class="document-name">📄 ${escapeHtml(result.document_name)}</span>
                <span class="chunk-number">Chunk #${result.chunk_number}</span>
            </div>
            <div class="result-score">Score: ${scoreDisplay}</div>
        </div>
        <div class="result-text">${escapeHtml(result.text)}</div>
        <div class="result-scores-detail">
            <div class="score-detail">
                <span class="score-label">BM25:</span>
                <span>${bm25Display}</span>
            </div>
            <div class="score-detail">
                <span class="score-label">Vector:</span>
                <span>${vectorDisplay}</span>
            </div>
            <div class="score-detail">
                <span class="score-label">Rank:</span>
                <span>#${rank}</span>
            </div>
        </div>
    `;
    
    return card;
}

// Show status message
function showStatus(element, message, type) {
    element.textContent = message;
    element.className = `status-message ${type}`;
    element.style.display = 'block';
    
    // Auto-hide success messages after 5 seconds
    if (type === 'success') {
        setTimeout(() => {
            element.style.display = 'none';
        }, 5000);
    }
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Check health on page load
async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        if (data.status !== 'healthy') {
            console.warn('Service health check failed:', data.message);
        }
    } catch (error) {
        console.error('Health check failed:', error);
    }
}

// Initialize
checkHealth();
