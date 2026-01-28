"""Upload handler for managing file uploads with duplicate detection."""

import hashlib
import logging
import time
from typing import Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class UploadHandler:
    """Handles file upload operations with duplicate detection and batch processing."""
    
    def __init__(self, neo4j_client, document_processor):
        """Initialize with dependencies.
        
        Args:
            neo4j_client: Neo4j client for database operations
            document_processor: Document processor for file processing
        """
        self.neo4j_client = neo4j_client
        self.document_processor = document_processor
    
    def compute_content_hash(self, file_content: bytes) -> str:
        """Compute SHA-256 hash of file content.
        
        Args:
            file_content: Raw bytes of the file
            
        Returns:
            Hexadecimal string representation of the hash
        """
        # Create SHA-256 hash object
        hash_obj = hashlib.sha256()
        
        # Update hash with file content
        hash_obj.update(file_content)
        
        # Return hexadecimal representation
        return hash_obj.hexdigest()
    
    def check_duplicates(self, filename: str, content_hash: str) -> dict:
        """Check for duplicate files by name and content.
        
        Args:
            filename: Name of the file
            content_hash: SHA-256 hash of file content
            
        Returns:
            Dictionary with keys:
            - 'filename_duplicate': bool
            - 'content_duplicate': bool
            - 'existing_doc_id': str or None
        """
        filename_duplicate = False
        content_duplicate = False
        existing_doc_id = None
        
        try:
            # Query for documents with matching filename
            filename_query = """
            MATCH (d:Document {name: $filename})
            RETURN d.id as id, d.content_hash as content_hash
            LIMIT 1
            """
            
            with self.neo4j_client._get_session() as session:
                filename_result = session.run(filename_query, filename=filename)
                filename_record = filename_result.single()
                
                if filename_record:
                    filename_duplicate = True
                    existing_doc_id = filename_record["id"]
                    
                    # Check if it's also a content duplicate
                    if filename_record["content_hash"] == content_hash:
                        content_duplicate = True
            
            # If we didn't find a content duplicate yet, check by content_hash
            if not content_duplicate and content_hash:
                content_query = """
                MATCH (d:Document {content_hash: $content_hash})
                RETURN d.id as id
                LIMIT 1
                """
                
                with self.neo4j_client._get_session() as session:
                    content_result = session.run(content_query, content_hash=content_hash)
                    content_record = content_result.single()
                    
                    if content_record:
                        content_duplicate = True
                        # Only set existing_doc_id if we didn't already find a filename duplicate
                        if not filename_duplicate:
                            existing_doc_id = content_record["id"]
        
        except Exception as e:
            logger.error(f"Error checking duplicates: {e}")
            # Re-raise to let caller handle the error
            raise
        
        return {
            'filename_duplicate': filename_duplicate,
            'content_duplicate': content_duplicate,
            'existing_doc_id': existing_doc_id
        }
    
    def _delete_document(self, doc_id: str) -> None:
        """Delete a document and all its chunks from Neo4j.
        
        Args:
            doc_id: Document ID to delete
            
        Raises:
            Exception: If deletion fails
        """
        try:
            # Delete document and all its chunks in a single query
            # This uses DETACH DELETE to remove all relationships automatically
            delete_query = """
            MATCH (d:Document {id: $doc_id})
            OPTIONAL MATCH (d)-[:CONTAINS]->(c:Chunk)
            DETACH DELETE d, c
            """
            
            with self.neo4j_client._get_session() as session:
                session.run(delete_query, doc_id=doc_id)
                logger.info(f"Deleted document {doc_id} and its chunks")
        
        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {e}")
            raise
    
    def handle_upload(self, file, user_choice: Optional[str] = None) -> dict:
        """Process a single file upload with duplicate handling.
        
        Args:
            file: File object from Flask request
            user_choice: One of 'skip', 'replace', 'keep_both', or None
            
        Returns:
            Dictionary with keys:
            - 'status': 'success', 'duplicate_detected', or 'error'
            - 'message': str
            - 'doc_id': str (if uploaded)
            - 'duplicate_info': dict (if duplicate detected)
            - 'processing_time': float (seconds)
        """
        start_time = time.time()
        
        try:
            # Read file content
            file.seek(0)  # Ensure we're at the start of the file
            file_content = file.read()
            filename = file.filename
            
            # Compute content hash
            content_hash = self.compute_content_hash(file_content)
            
            # Check for duplicates
            duplicate_info = self.check_duplicates(filename, content_hash)
            
            # If duplicate detected and no user choice provided, return duplicate status
            if (duplicate_info['filename_duplicate'] or duplicate_info['content_duplicate']) and user_choice is None:
                processing_time = time.time() - start_time
                return {
                    'status': 'duplicate_detected',
                    'message': 'Duplicate file detected',
                    'duplicate_info': duplicate_info,
                    'processing_time': processing_time
                }
            
            # Handle user choice for duplicates
            if duplicate_info['filename_duplicate'] or duplicate_info['content_duplicate']:
                if user_choice == 'skip':
                    # Skip upload, keep existing document
                    processing_time = time.time() - start_time
                    return {
                        'status': 'success',
                        'message': 'File skipped, existing document preserved',
                        'doc_id': duplicate_info['existing_doc_id'],
                        'processing_time': processing_time
                    }
                
                elif user_choice == 'replace':
                    # Delete existing document and upload new one
                    existing_doc_id = duplicate_info['existing_doc_id']
                    if existing_doc_id:
                        self._delete_document(existing_doc_id)
                    # Continue with upload using original filename
                
                elif user_choice == 'keep_both':
                    # Generate unique filename and upload
                    filename = self.generate_unique_filename(filename)
                
                else:
                    processing_time = time.time() - start_time
                    return {
                        'status': 'error',
                        'message': f'Invalid user_choice: {user_choice}. Must be one of: skip, replace, keep_both',
                        'processing_time': processing_time
                    }
            
            # Process the file
            # Decode content if it's bytes (assuming UTF-8 text files)
            try:
                if isinstance(file_content, bytes):
                    text_content = file_content.decode('utf-8')
                else:
                    text_content = file_content
            except UnicodeDecodeError:
                processing_time = time.time() - start_time
                return {
                    'status': 'error',
                    'message': 'Unable to decode file content. Only UTF-8 text files are supported.',
                    'processing_time': processing_time
                }
            
            # Process document through the fast pipeline (without embeddings)
            result = self.document_processor.process_document_without_embeddings(filename, text_content, content_hash)
            
            processing_time = time.time() - start_time
            logger.info(f"Upload processing completed in {processing_time:.2f} seconds")
            
            if result.success:
                return {
                    'status': 'success',
                    'message': 'File uploaded successfully (embeddings pending)',
                    'doc_id': result.document_id,
                    'chunk_count': result.chunk_count,
                    'embeddings_pending': True,
                    'processing_time': processing_time
                }
            else:
                return {
                    'status': 'error',
                    'message': result.error or 'Failed to process document',
                    'processing_time': processing_time
                }
        
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error handling upload (took {processing_time:.2f}s): {e}")
            return {
                'status': 'error',
                'message': f'Upload failed: {str(e)}',
                'processing_time': processing_time
            }
    
    def handle_batch_upload(self, files: list, progress_callback=None) -> list:
        """Process multiple file uploads with optimized batch processing.
        
        This method implements a two-phase approach:
        1. Create all Document nodes first
        2. Process chunks and embeddings for each document
        
        Args:
            files: List of file objects
            progress_callback: Optional callback function for progress updates
            
        Returns:
            List of result dictionaries (one per file)
        """
        results = []
        documents_to_process = []
        
        # Phase 1: Create all Document nodes
        logger.info(f"Phase 1: Creating Document nodes for {len(files)} files")
        
        for file in files:
            try:
                # Read file content
                file.seek(0)
                file_content = file.read()
                filename = file.filename
                
                # Compute content hash
                content_hash = self.compute_content_hash(file_content)
                
                # Check for duplicates
                duplicate_info = self.check_duplicates(filename, content_hash)
                
                # For batch upload, we'll detect duplicates but not process them
                # The frontend will handle duplicate resolution
                if duplicate_info['filename_duplicate'] or duplicate_info['content_duplicate']:
                    result = {
                        'status': 'duplicate_detected',
                        'message': 'Duplicate file detected',
                        'filename': filename,
                        'duplicate_info': duplicate_info
                    }
                    results.append(result)
                    continue
                
                # Decode content
                try:
                    if isinstance(file_content, bytes):
                        text_content = file_content.decode('utf-8')
                    else:
                        text_content = file_content
                except UnicodeDecodeError:
                    result = {
                        'status': 'error',
                        'message': 'Unable to decode file content. Only UTF-8 text files are supported.',
                        'filename': filename
                    }
                    results.append(result)
                    continue
                
                # Create Document node (without chunks yet)
                document_id = self.neo4j_client.create_document(filename, text_content, content_hash)
                logger.info(f"Created Document node {document_id} for {filename}")
                
                # Store for Phase 2 processing
                documents_to_process.append({
                    'document_id': document_id,
                    'filename': filename,
                    'content': text_content,
                    'content_hash': content_hash
                })
                
                result = {
                    'status': 'document_created',
                    'message': 'Document node created, processing chunks...',
                    'filename': filename,
                    'doc_id': document_id
                }
                results.append(result)
                
                if progress_callback:
                    progress_callback(filename, 'document_created')
                
            except Exception as e:
                logger.error(f"Error creating document for {file.filename}: {e}")
                result = {
                    'status': 'error',
                    'message': f'Failed to create document: {str(e)}',
                    'filename': file.filename
                }
                results.append(result)
        
        # Phase 2: Process chunks and embeddings for all documents
        logger.info(f"Phase 2: Processing chunks for {len(documents_to_process)} documents")
        
        for i, doc_data in enumerate(documents_to_process):
            try:
                logger.info(f"Processing chunks for document {i+1}/{len(documents_to_process)}: {doc_data['filename']}")
                
                # Process chunks and embeddings
                result = self.document_processor.process_document_chunks_only(
                    document_id=doc_data['document_id'],
                    filename=doc_data['filename'],
                    content=doc_data['content']
                )
                
                # Update result status
                for res in results:
                    if res.get('doc_id') == doc_data['document_id']:
                        if result.success:
                            res['status'] = 'success'
                            res['message'] = f'Uploaded successfully with {result.chunk_count} chunks'
                            res['chunk_count'] = result.chunk_count
                        else:
                            res['status'] = 'error'
                            res['message'] = result.error or 'Failed to process chunks'
                        break
                
                if progress_callback:
                    progress_callback(doc_data['filename'], 'chunks_processed')
                
            except Exception as e:
                logger.error(f"Error processing chunks for {doc_data['filename']}: {e}")
                # Update result status
                for res in results:
                    if res.get('doc_id') == doc_data['document_id']:
                        res['status'] = 'error'
                        res['message'] = f'Failed to process chunks: {str(e)}'
                        break
        
        return results
    
    def generate_unique_filename(self, filename: str) -> str:
        """Generate a unique filename by appending timestamp.
        
        Args:
            filename: Original filename
            
        Returns:
            Modified filename with timestamp
        """
        # Get current timestamp in format YYYYMMDD_HHMMSS
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Split filename into name and extension
        if '.' in filename:
            # Find the last dot to handle filenames like "file.tar.gz"
            last_dot_index = filename.rfind('.')
            name = filename[:last_dot_index]
            extension = filename[last_dot_index:]
            return f"{name}_{timestamp}{extension}"
        else:
            # No extension
            return f"{filename}_{timestamp}"
    
    def generate_embeddings(self, document_id: str) -> dict:
        """Generate embeddings for a document's chunks (background task).
        
        Args:
            document_id: ID of the document to generate embeddings for
            
        Returns:
            Dictionary with status, result information, and processing_time
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting background embedding generation for document: {document_id}")
            
            result = self.document_processor.generate_embeddings_for_document(document_id)
            
            processing_time = time.time() - start_time
            logger.info(f"Embedding generation completed in {processing_time:.2f} seconds")
            
            if result.success:
                return {
                    'status': 'success',
                    'message': f'Generated embeddings for {result.chunk_count} chunks',
                    'doc_id': document_id,
                    'chunk_count': result.chunk_count,
                    'processing_time': processing_time
                }
            else:
                return {
                    'status': 'error',
                    'message': result.error or 'Failed to generate embeddings',
                    'doc_id': document_id,
                    'processing_time': processing_time
                }
        
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error generating embeddings for {document_id} (took {processing_time:.2f}s): {e}")
            return {
                'status': 'error',
                'message': f'Failed to generate embeddings: {str(e)}',
                'doc_id': document_id,
                'processing_time': processing_time
            }
