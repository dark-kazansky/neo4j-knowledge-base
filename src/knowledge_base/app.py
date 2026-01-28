"""Flask web application for Knowledge Base system."""

import json
import logging
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, Response
from werkzeug.utils import secure_filename
import os

from .config import AppConfig
from .neo4j_client import Neo4jClient
from .embedding_client import EmbeddingClient
from .semantic_chunker import SemanticChunker
from .document_processor import DocumentProcessor
from .search_engine import SearchEngine
from .hybrid_ranker import HybridRanker
from .enhanced_search_ranker import EnhancedSearchRanker
from .upload_handler import UploadHandler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder='static', static_url_path='')

# Load configuration
config = AppConfig.from_env()

# Initialize components
neo4j_client = None
embedding_client = None
text_chunker = None
document_processor = None
search_engine = None
upload_handler = None


def init_components():
    """Initialize all application components."""
    global neo4j_client, embedding_client, text_chunker, document_processor, search_engine, upload_handler
    
    try:
        logger.info("Initializing application components...")
        
        # Initialize Neo4j client
        neo4j_client = Neo4jClient(config.neo4j)
        neo4j_client.connect()
        logger.info("Neo4j client connected")
        
        # Initialize embedding client
        embedding_client = EmbeddingClient(config.embedding)
        logger.info("Embedding client initialized")
        
        # Initialize semantic chunker with embedding-based similarity
        # Uses embeddings to detect topic changes and create semantic boundaries
        text_chunker = SemanticChunker(
            embedding_client=embedding_client,
            min_chunk_size=512,
            max_chunk_size=2048,
            similarity_threshold=0.75
        )
        logger.info("Semantic chunker initialized with min_chunk_size=512, max_chunk_size=2048, similarity_threshold=0.75")
        
        # Initialize document processor
        document_processor = DocumentProcessor(
            neo4j_client=neo4j_client,
            text_chunker=text_chunker,
            embedding_client=embedding_client
        )
        logger.info("Document processor initialized")
        
        # Initialize hybrid ranker
        hybrid_ranker = HybridRanker()
        logger.info("Hybrid ranker initialized")
        
        # Initialize enhanced search ranker with threshold for scaled RRF scores
        # RRF scores are scaled by 100, so range is ~0.1-3.0 instead of 0.001-0.03
        enhanced_ranker = EnhancedSearchRanker(score_threshold=0.1)
        logger.info("Enhanced search ranker initialized")
        
        # Initialize search engine
        search_engine = SearchEngine(
            neo4j_client=neo4j_client,
            embedding_client=embedding_client,
            hybrid_ranker=hybrid_ranker,
            config=config.search,
            enhanced_ranker=enhanced_ranker
        )
        logger.info("Search engine initialized")
        
        # Initialize upload handler
        upload_handler = UploadHandler(
            neo4j_client=neo4j_client,
            document_processor=document_processor
        )
        logger.info("Upload handler initialized")
        
        logger.info("All components initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}", exc_info=True)
        raise


def cleanup_components():
    """Cleanup application components."""
    global neo4j_client
    
    try:
        if neo4j_client:
            neo4j_client.disconnect()
            logger.info("Neo4j client disconnected")
    except Exception as e:
        logger.error(f"Error during cleanup: {e}", exc_info=True)


# Serve static files (HTML, CSS, JS)
@app.route('/')
def index():
    """Serve the main index.html page."""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """Serve static files."""
    return send_from_directory(app.static_folder, path)


# Health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify service status."""
    try:
        # Check if components are initialized
        if not all([neo4j_client, embedding_client, document_processor, search_engine, upload_handler]):
            return jsonify({
                'status': 'unhealthy',
                'message': 'Components not initialized'
            }), 503
        
        # Could add more detailed health checks here
        return jsonify({
            'status': 'healthy',
            'message': 'All services operational'
        }), 200
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'message': str(e)
        }), 503


# Upload endpoint with streaming progress
@app.route('/api/upload/stream', methods=['POST'])
def upload_with_stream():
    """Handle file upload with streaming progress updates.
    
    This endpoint processes the file and sends progress updates as Server-Sent Events.
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        filename = data.get('filename')
        content = data.get('content')
        user_choice = data.get('user_choice')
        
        # Validate
        if not filename or not content:
            return jsonify({
                'success': False,
                'error': 'Missing filename or content'
            }), 400
        
        # Process with progress tracking
        def generate_progress():
            try:
                # Step 1: Validate
                yield f"data: {json.dumps({'step': 'validating', 'message': 'Validating file...'})}\n\n"
                
                if not filename.endswith('.txt'):
                    yield f"data: {json.dumps({'step': 'error', 'message': 'Only text files are supported'})}\n\n"
                    return
                
                if not content.strip():
                    yield f"data: {json.dumps({'step': 'error', 'message': 'File content is empty'})}\n\n"
                    return
                
                # Step 2: Create file object
                yield f"data: {json.dumps({'step': 'preparing', 'message': 'Preparing upload...'})}\n\n"
                
                from io import BytesIO
                file_obj = BytesIO(content.encode('utf-8'))
                file_obj.filename = secure_filename(filename)
                
                # Step 3: Process upload
                yield f"data: {json.dumps({'step': 'uploading', 'message': 'Processing upload...'})}\n\n"
                
                result = upload_handler.handle_upload(file_obj, user_choice=user_choice)
                
                # Step 4: Return result
                if result['status'] == 'success':
                    yield f"data: {json.dumps({'step': 'complete', 'message': result.get('message', 'Upload complete'), 'doc_id': result.get('doc_id')})}\n\n"
                else:
                    yield f"data: {json.dumps({'step': 'error', 'message': result.get('message', 'Upload failed')})}\n\n"
                
            except Exception as e:
                logger.error(f"Streaming upload error: {e}", exc_info=True)
                yield f"data: {json.dumps({'step': 'error', 'message': str(e)})}\n\n"
        
        return Response(generate_progress(), mimetype='text/event-stream')
        
    except Exception as e:
        logger.error(f"Upload stream endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Upload endpoint
@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle file upload and document processing (fast upload without embeddings).
    
    Expects JSON body with:
        - filename: Name of the file
        - content: Text content of the file
        - user_choice: Optional duplicate handling choice ('skip', 'replace', 'keep_both')
    
    Returns:
        JSON response with processing result (embeddings_pending: true)
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        # Check if data is None or empty
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        filename = data.get('filename')
        content = data.get('content')
        user_choice = data.get('user_choice')
        
        # Validate filename
        if not filename:
            return jsonify({
                'success': False,
                'error': 'Filename is required'
            }), 400
        
        # Validate file type
        if not filename.endswith('.txt'):
            return jsonify({
                'success': False,
                'error': 'Only text files are supported'
            }), 400
        
        # Validate content
        if not content:
            return jsonify({
                'success': False,
                'error': 'File is empty'
            }), 400
        
        if not content.strip():
            return jsonify({
                'success': False,
                'error': 'File content is empty'
            }), 400
        
        # Check file size (if configured)
        if len(content.encode('utf-8')) > config.max_file_size:
            return jsonify({
                'success': False,
                'error': f'File size exceeds maximum allowed size ({config.max_file_size} bytes)'
            }), 400
        
        # Secure the filename
        secure_name = secure_filename(filename)
        
        # Create a file-like object for the upload handler
        from io import BytesIO
        file_obj = BytesIO(content.encode('utf-8'))
        file_obj.filename = secure_name
        
        # Use upload handler to process the file (fast upload without embeddings)
        logger.info(f"Processing fast upload: {secure_name}")
        result = upload_handler.handle_upload(file_obj, user_choice=user_choice)
        
        if result['status'] == 'success':
            return jsonify({
                'success': True,
                'document_id': result.get('doc_id'),
                'document_name': secure_name,
                'chunk_count': result.get('chunk_count', 0),
                'embeddings_pending': result.get('embeddings_pending', False),
                'processing_time': result.get('processing_time', 0),
                'message': result.get('message', 'File uploaded successfully')
            }), 200
        elif result['status'] == 'duplicate_detected':
            return jsonify({
                'success': False,
                'duplicate_detected': True,
                'duplicate_info': result.get('duplicate_info'),
                'processing_time': result.get('processing_time', 0),
                'message': result.get('message', 'Duplicate file detected')
            }), 409  # Conflict status code
        else:
            return jsonify({
                'success': False,
                'processing_time': result.get('processing_time', 0),
                'error': result.get('message', 'Upload failed')
            }), 500
    
    except Exception as e:
        logger.error(f"Upload endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': 'No data provided' if 'JSON' in str(e) else str(e)
        }), 400 if 'JSON' in str(e) else 500


# Embedding generation endpoint
@app.route('/api/embeddings/generate', methods=['POST'])
def generate_embeddings():
    """Generate embeddings for a document's chunks (background task).
    
    Expects JSON body with:
        - document_id: ID of the document to generate embeddings for
    
    Returns:
        JSON response with generation result
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        document_id = data.get('document_id')
        
        if not document_id:
            return jsonify({
                'success': False,
                'error': 'document_id is required'
            }), 400
        
        logger.info(f"Generating embeddings for document: {document_id}")
        result = upload_handler.generate_embeddings(document_id)
        
        if result['status'] == 'success':
            return jsonify({
                'success': True,
                'document_id': document_id,
                'chunk_count': result.get('chunk_count', 0),
                'processing_time': result.get('processing_time', 0),
                'message': result.get('message', 'Embeddings generated successfully')
            }), 200
        else:
            return jsonify({
                'success': False,
                'processing_time': result.get('processing_time', 0),
                'error': result.get('message', 'Failed to generate embeddings')
            }), 500
    
    except Exception as e:
        logger.error(f"Embedding generation endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Batch upload endpoint with detailed progress tracking
@app.route('/api/upload/batch/progress', methods=['POST'])
def upload_batch_with_progress():
    """Handle batch file upload with detailed progress tracking.
    
    Expects JSON body with:
        - files: List of file objects, each with 'filename' and 'content'
        - user_choices: Optional dict mapping filename to user choice
    
    Returns:
        JSON response with progress updates for each file
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        # Check if data is None or empty
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        files_data = data.get('files', [])
        user_choices = data.get('user_choices', {})
        
        if not files_data:
            return jsonify({
                'success': False,
                'error': 'No files provided'
            }), 400
        
        # Process files with detailed progress tracking
        results = []
        
        for file_data in files_data:
            filename = file_data.get('filename')
            content = file_data.get('content')
            user_choice = user_choices.get(filename)
            
            if not filename or not content:
                results.append({
                    'filename': filename or 'unknown',
                    'status': 'error',
                    'message': 'Missing filename or content',
                    'progress': []
                })
                continue
            
            # Track progress for this file
            progress = []
            
            try:
                # Step 1: Validate file
                progress.append({'step': 'validating', 'message': 'Validating file...', 'timestamp': datetime.now().isoformat()})
                
                # Validate file type
                if not filename.endswith('.txt'):
                    results.append({
                        'filename': filename,
                        'status': 'error',
                        'message': 'Only text files are supported',
                        'progress': progress
                    })
                    continue
                
                # Validate content
                if not content.strip():
                    results.append({
                        'filename': filename,
                        'status': 'error',
                        'message': 'File content is empty',
                        'progress': progress
                    })
                    continue
                
                # Step 2: Compute hash
                progress.append({'step': 'hashing', 'message': 'Computing content hash...', 'timestamp': datetime.now().isoformat()})
                from io import BytesIO
                file_obj = BytesIO(content.encode('utf-8'))
                file_obj.filename = secure_filename(filename)
                file_obj.seek(0)
                file_content = file_obj.read()
                content_hash = upload_handler.compute_content_hash(file_content)
                
                # Step 3: Check duplicates
                progress.append({'step': 'checking_duplicates', 'message': 'Checking for duplicates...', 'timestamp': datetime.now().isoformat()})
                duplicate_info = upload_handler.check_duplicates(filename, content_hash)
                
                # Handle duplicates
                if (duplicate_info['filename_duplicate'] or duplicate_info['content_duplicate']) and not user_choice:
                    results.append({
                        'filename': filename,
                        'status': 'duplicate_detected',
                        'message': 'Duplicate file detected',
                        'duplicate_info': duplicate_info,
                        'progress': progress
                    })
                    continue
                
                # Handle user choice for duplicates
                if duplicate_info['filename_duplicate'] or duplicate_info['content_duplicate']:
                    if user_choice == 'skip':
                        progress.append({'step': 'skipped', 'message': 'Skipped (duplicate)', 'timestamp': datetime.now().isoformat()})
                        results.append({
                            'filename': filename,
                            'status': 'skipped',
                            'message': 'File skipped',
                            'progress': progress
                        })
                        continue
                    elif user_choice == 'replace':
                        progress.append({'step': 'deleting_old', 'message': 'Deleting existing document...', 'timestamp': datetime.now().isoformat()})
                        existing_doc_id = duplicate_info['existing_doc_id']
                        if existing_doc_id:
                            upload_handler._delete_document(existing_doc_id)
                    elif user_choice == 'keep_both':
                        progress.append({'step': 'renaming', 'message': 'Generating unique filename...', 'timestamp': datetime.now().isoformat()})
                        filename = upload_handler.generate_unique_filename(filename)
                        file_obj.filename = secure_filename(filename)
                
                # Step 4: Create Document node
                progress.append({'step': 'creating_document', 'message': 'Creating document node...', 'timestamp': datetime.now().isoformat()})
                document_id = neo4j_client.create_document(filename, content, content_hash)
                
                # Step 5: Chunk text
                progress.append({'step': 'chunking', 'message': 'Chunking text...', 'timestamp': datetime.now().isoformat()})
                chunk_texts = text_chunker.chunk_text(content)
                chunk_count = len(chunk_texts)
                progress.append({'step': 'chunking_complete', 'message': f'Created {chunk_count} chunks', 'timestamp': datetime.now().isoformat()})
                
                # Step 6: Process each chunk
                chunk_ids = []
                for chunk_number, chunk_text in enumerate(chunk_texts, start=1):
                    # Generate embedding
                    progress.append({
                        'step': 'embedding',
                        'message': f'Generating embedding for chunk {chunk_number}/{chunk_count}...',
                        'chunk_number': chunk_number,
                        'total_chunks': chunk_count,
                        'timestamp': datetime.now().isoformat()
                    })
                    vector = embedding_client.generate_embedding(chunk_text)
                    
                    # Create chunk node
                    progress.append({
                        'step': 'creating_chunk',
                        'message': f'Creating chunk node {chunk_number}/{chunk_count}...',
                        'chunk_number': chunk_number,
                        'total_chunks': chunk_count,
                        'timestamp': datetime.now().isoformat()
                    })
                    chunk_id = neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk_number,
                        fulltext=chunk_text,
                        vector=vector
                    )
                    chunk_ids.append(chunk_id)
                    
                    # Create CONTAINS relationship
                    neo4j_client.create_contains_relationship(document_id, chunk_id)
                
                # Step 7: Create NEXT relationships
                progress.append({'step': 'creating_relationships', 'message': 'Creating chunk relationships...', 'timestamp': datetime.now().isoformat()})
                for i in range(len(chunk_ids) - 1):
                    neo4j_client.create_next_relationship(chunk_ids[i], chunk_ids[i + 1])
                
                # Step 8: Complete
                progress.append({'step': 'complete', 'message': f'Upload complete! ({chunk_count} chunks)', 'timestamp': datetime.now().isoformat()})
                
                results.append({
                    'filename': filename,
                    'status': 'success',
                    'message': 'File uploaded successfully',
                    'doc_id': document_id,
                    'chunk_count': chunk_count,
                    'progress': progress
                })
                
            except Exception as e:
                logger.error(f"Error processing {filename}: {e}", exc_info=True)
                progress.append({'step': 'error', 'message': f'Error: {str(e)}', 'timestamp': datetime.now().isoformat()})
                results.append({
                    'filename': filename,
                    'status': 'error',
                    'message': str(e),
                    'progress': progress
                })
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(results)
        }), 200
    
    except Exception as e:
        logger.error(f"Batch upload endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Batch upload endpoint
@app.route('/api/upload/batch', methods=['POST'])
def upload_batch():
    """Handle batch file upload.
    
    Expects JSON body with:
        - files: List of file objects, each with 'filename' and 'content'
    
    Returns:
        JSON response with list of results for each file
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        # Check if data is None or empty
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        files_data = data.get('files', [])
        
        if not files_data:
            return jsonify({
                'success': False,
                'error': 'No files provided'
            }), 400
        
        # Create file-like objects for each file
        from io import BytesIO
        file_objects = []
        
        for file_data in files_data:
            filename = file_data.get('filename')
            content = file_data.get('content')
            
            if not filename or not content:
                continue
            
            # Secure the filename
            secure_name = secure_filename(filename)
            
            # Create file-like object
            file_obj = BytesIO(content.encode('utf-8'))
            file_obj.filename = secure_name
            file_objects.append(file_obj)
        
        # Process batch upload
        logger.info(f"Processing batch upload: {len(file_objects)} files")
        results = upload_handler.handle_batch_upload(file_objects)
        
        # Format results for response
        response_results = []
        for result in results:
            response_results.append({
                'filename': result.get('filename'),
                'status': result.get('status'),
                'message': result.get('message'),
                'doc_id': result.get('doc_id'),
                'duplicate_info': result.get('duplicate_info')
            })
        
        return jsonify({
            'success': True,
            'results': response_results,
            'total': len(response_results)
        }), 200
    
    except Exception as e:
        logger.error(f"Batch upload endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# Search endpoint
@app.route('/api/search', methods=['POST'])
def search():
    """Handle search query.
    
    Expects JSON body with:
        - query: Search query text
    
    Returns:
        JSON response with search results
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        # Check if data is None or empty
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        query = data.get('query')
        
        # Validate query
        if not query:
            return jsonify({
                'success': False,
                'error': 'Search query is required'
            }), 400
        
        if not query.strip():
            return jsonify({
                'success': False,
                'error': 'Search query cannot be empty'
            }), 400
        
        # Execute search
        logger.info(f"Executing search for query: {query[:50]}...")
        results = search_engine.search(query)
        
        # Check if we got enhanced results (dict) or regular results (list)
        if isinstance(results, dict):
            # Enhanced results with document grouping
            # Convert SearchResult objects to JSON-serializable format
            documents_data = []
            for doc in results['documents']:
                documents_data.append({
                    'doc_id': doc['doc_id'],
                    'filename': doc['filename'],
                    'aggregated_score': doc['aggregated_score'],
                    'chunk_count': doc['chunk_count']
                })
            
            chunks_by_doc_data = {}
            for doc_id, chunks in results['chunks_by_doc'].items():
                chunks_by_doc_data[doc_id] = [
                    {
                        'chunk_id': chunk.chunk_id,
                        'document_name': chunk.document_name,
                        'chunk_number': chunk.chunk_number,
                        'text': chunk.text,
                        'score': chunk.score,
                        'bm25_score': chunk.bm25_score,
                        'vector_score': chunk.vector_score
                    }
                    for chunk in chunks
                ]
            
            return jsonify({
                'success': True,
                'documents': documents_data,
                'chunks_by_doc': chunks_by_doc_data,
                'total_documents': len(documents_data)
            }), 200
        else:
            # Regular results (list of SearchResult objects)
            results_data = [
                {
                    'chunk_id': r.chunk_id,
                    'document_name': r.document_name,
                    'chunk_number': r.chunk_number,
                    'text': r.text,
                    'score': r.score,
                    'bm25_score': r.bm25_score,
                    'vector_score': r.vector_score
                }
                for r in results
            ]
            
            return jsonify({
                'success': True,
                'results': results_data,
                'count': len(results_data)
            }), 200
        
    except ValueError as e:
        # Handle validation errors
        logger.warning(f"Search validation error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Search endpoint error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': 'No data provided' if 'JSON' in str(e) else str(e)
        }), 400 if 'JSON' in str(e) else 500


def create_app():
    """Create and configure the Flask application."""
    init_components()
    return app


def run_app():
    """Run the Flask application."""
    try:
        init_components()
        app.run(
            host=config.flask_host,
            port=config.flask_port,
            debug=config.flask_debug
        )
    finally:
        cleanup_components()


if __name__ == '__main__':
    run_app()
