"""Document processing pipeline."""

import logging
from typing import Optional

from .neo4j_client import Neo4jClient
from .text_chunker import TextChunker, EnhancedTextChunker
from .semantic_chunker import SemanticChunker
from .embedding_client import EmbeddingClient
from .models import ProcessingResult

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Orchestrates the document upload and processing pipeline."""

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        text_chunker: TextChunker,
        embedding_client: EmbeddingClient
    ):
        """Initialize DocumentProcessor with required components.
        
        Args:
            neo4j_client: Client for Neo4j database operations
            text_chunker: Client for text chunking (TextChunker or EnhancedTextChunker)
            embedding_client: Client for generating embeddings
        """
        self.neo4j_client = neo4j_client
        self.text_chunker = text_chunker
        self.embedding_client = embedding_client
        
        # Check if we're using EnhancedTextChunker or SemanticChunker (both return List[str])
        self.use_enhanced_chunker = isinstance(text_chunker, (EnhancedTextChunker, SemanticChunker))

    def process_document_chunks_only(self, document_id: str, filename: str, content: str) -> ProcessingResult:
        """Process chunks and embeddings for an already-created document.
        
        This method is used in batch processing where Document nodes are created first,
        then chunks are processed separately. It performs:
        1. Chunk the text using TextChunker
        2. Generate embeddings for each chunk using EmbeddingClient
        3. Create Chunk nodes with vectors in Neo4j
        4. Create CONTAINS relationships from Document to Chunks
        5. Create NEXT relationships between sequential Chunks
        
        Args:
            document_id: ID of the already-created Document node
            filename: Name of the document file (for logging)
            content: Full text content of the document
            
        Returns:
            ProcessingResult with document ID, name, chunk count, and success status
        """
        try:
            logger.info(f"Processing chunks for document: {filename} (ID: {document_id})")
            
            # Step 1: Chunk the text using TextChunker
            logger.debug("Chunking document text")
            
            # Handle both TextChunker and EnhancedTextChunker
            if self.use_enhanced_chunker:
                # EnhancedTextChunker returns List[str]
                chunk_texts = self.text_chunker.chunk_text(content)
                chunk_count = len(chunk_texts)
                logger.info(f"Created {chunk_count} chunks using EnhancedTextChunker")
            else:
                # TextChunker returns List[Chunk]
                chunks = self.text_chunker.chunk(content)
                chunk_count = len(chunks)
                logger.info(f"Created {chunk_count} chunks using TextChunker")
            
            # If no chunks were created (empty document), return early
            if chunk_count == 0:
                logger.warning("No chunks created for empty document")
                return ProcessingResult(
                    document_id=document_id,
                    document_name=filename,
                    chunk_count=0,
                    success=True
                )
            
            # Process each chunk
            chunk_ids = []
            
            if self.use_enhanced_chunker:
                # EnhancedTextChunker: iterate over chunk texts with index
                for chunk_number, chunk_text in enumerate(chunk_texts, start=1):
                    logger.debug(f"Processing chunk {chunk_number}/{chunk_count}")
                    
                    # Step 2: Generate embedding for the chunk
                    logger.debug(f"Generating embedding for chunk {chunk_number}")
                    vector = self.embedding_client.generate_embedding(chunk_text)
                    logger.debug(f"Generated embedding with dimension {len(vector)}")
                    
                    # Step 3: Create Chunk node with vector in Neo4j
                    logger.debug(f"Creating Chunk node for chunk {chunk_number}")
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk_number,
                        fulltext=chunk_text,
                        vector=vector
                    )
                    chunk_ids.append(chunk_id)
                    logger.debug(f"Created Chunk node with ID: {chunk_id}")
                    
                    # Step 4: Create CONTAINS relationship
                    logger.debug(f"Creating CONTAINS relationship for chunk {chunk_number}")
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            else:
                # TextChunker: iterate over Chunk objects
                for chunk in chunks:
                    logger.debug(f"Processing chunk {chunk.chunk_number}/{chunk_count}")
                    
                    # Step 2: Generate embedding for the chunk
                    logger.debug(f"Generating embedding for chunk {chunk.chunk_number}")
                    vector = self.embedding_client.generate_embedding(chunk.text)
                    logger.debug(f"Generated embedding with dimension {len(vector)}")
                    
                    # Step 3: Create Chunk node with vector in Neo4j
                    logger.debug(f"Creating Chunk node for chunk {chunk.chunk_number}")
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk.chunk_number,
                        fulltext=chunk.text,
                        vector=vector
                    )
                    chunk_ids.append(chunk_id)
                    logger.debug(f"Created Chunk node with ID: {chunk_id}")
                    
                    # Step 4: Create CONTAINS relationship
                    logger.debug(f"Creating CONTAINS relationship for chunk {chunk.chunk_number}")
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            
            # Step 5: Create NEXT relationships between sequential chunks
            logger.debug("Creating NEXT relationships between chunks")
            for i in range(len(chunk_ids) - 1):
                from_chunk_id = chunk_ids[i]
                to_chunk_id = chunk_ids[i + 1]
                logger.debug(f"Creating NEXT relationship: chunk {i+1} -> chunk {i+2}")
                self.neo4j_client.create_next_relationship(from_chunk_id, to_chunk_id)
            
            logger.info(f"Successfully processed chunks for document: {filename} with {chunk_count} chunks")
            
            return ProcessingResult(
                document_id=document_id,
                document_name=filename,
                chunk_count=chunk_count,
                success=True
            )
            
        except Exception as e:
            error_msg = f"Failed to process chunks for document {filename}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ProcessingResult(
                document_id=document_id,
                document_name=filename,
                chunk_count=0,
                success=False,
                error=error_msg
            )

    def process_document_without_embeddings(self, filename: str, content: str, content_hash: Optional[str] = None) -> ProcessingResult:
        """Process a document WITHOUT generating embeddings (fast upload).
        
        This method performs:
        1. Create Document node in Neo4j
        2. Chunk the text using TextChunker
        3. Create Chunk nodes WITHOUT vectors (empty list)
        4. Create CONTAINS relationships from Document to Chunks
        5. Create NEXT relationships between sequential Chunks
        
        Embeddings can be generated later using generate_embeddings_for_document().
        
        Args:
            filename: Name of the document file
            content: Full text content of the document
            content_hash: SHA-256 hash of file content (optional)
            
        Returns:
            ProcessingResult with document ID, name, chunk count, and success status
        """
        try:
            logger.info(f"Starting fast document upload (no embeddings) for: {filename}")
            
            # Step 1: Create Document node in Neo4j
            logger.debug("Creating Document node in Neo4j")
            document_id = self.neo4j_client.create_document(filename, content, content_hash)
            logger.info(f"Created Document node with ID: {document_id}")
            
            # Step 2: Chunk the text using TextChunker
            logger.debug("Chunking document text")
            
            if self.use_enhanced_chunker:
                chunk_texts = self.text_chunker.chunk_text(content)
                chunk_count = len(chunk_texts)
                logger.info(f"Created {chunk_count} chunks using EnhancedTextChunker")
            else:
                chunks = self.text_chunker.chunk(content)
                chunk_count = len(chunks)
                logger.info(f"Created {chunk_count} chunks using TextChunker")
            
            if chunk_count == 0:
                logger.warning("No chunks created for empty document")
                return ProcessingResult(
                    document_id=document_id,
                    document_name=filename,
                    chunk_count=0,
                    success=True
                )
            
            # Process each chunk WITHOUT embeddings
            chunk_ids = []
            
            if self.use_enhanced_chunker:
                for chunk_number, chunk_text in enumerate(chunk_texts, start=1):
                    logger.debug(f"Creating chunk {chunk_number}/{chunk_count} without embedding")
                    
                    # Create Chunk node with empty vector
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk_number,
                        fulltext=chunk_text,
                        vector=[]  # Empty vector - embeddings will be added later
                    )
                    chunk_ids.append(chunk_id)
                    
                    # Create CONTAINS relationship
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            else:
                for chunk in chunks:
                    logger.debug(f"Creating chunk {chunk.chunk_number}/{chunk_count} without embedding")
                    
                    # Create Chunk node with empty vector
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk.chunk_number,
                        fulltext=chunk.text,
                        vector=[]  # Empty vector - embeddings will be added later
                    )
                    chunk_ids.append(chunk_id)
                    
                    # Create CONTAINS relationship
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            
            # Create NEXT relationships between sequential chunks
            logger.debug("Creating NEXT relationships between chunks")
            for i in range(len(chunk_ids) - 1):
                self.neo4j_client.create_next_relationship(chunk_ids[i], chunk_ids[i + 1])
            
            logger.info(f"Fast upload complete for: {filename} with {chunk_count} chunks (embeddings pending)")
            
            return ProcessingResult(
                document_id=document_id,
                document_name=filename,
                chunk_count=chunk_count,
                success=True
            )
            
        except Exception as e:
            error_msg = f"Failed to process document {filename}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ProcessingResult(
                document_id="",
                document_name=filename,
                chunk_count=0,
                success=False,
                error=error_msg
            )

    def generate_embeddings_for_document(self, document_id: str) -> ProcessingResult:
        """Generate embeddings for all chunks of a document.
        
        This method queries existing chunks for a document and generates embeddings
        for each chunk, updating the chunk nodes with embedding vectors.
        
        Args:
            document_id: ID of the document to generate embeddings for
            
        Returns:
            ProcessingResult with success status and chunk count
        """
        try:
            logger.info(f"Generating embeddings for document: {document_id}")
            
            # Query all chunks for this document
            query = """
            MATCH (d:Document {id: $document_id})-[:CONTAINS]->(c:Chunk)
            RETURN c.id as chunk_id, c.fulltext as text, c.chunkNumber as chunk_number
            ORDER BY c.chunkNumber
            """
            
            chunks_data = []
            with self.neo4j_client._get_session() as session:
                result = session.run(query, document_id=document_id)
                for record in result:
                    chunks_data.append({
                        'chunk_id': record['chunk_id'],
                        'text': record['text'],
                        'chunk_number': record['chunk_number']
                    })
            
            if not chunks_data:
                logger.warning(f"No chunks found for document {document_id}")
                return ProcessingResult(
                    document_id=document_id,
                    document_name="",
                    chunk_count=0,
                    success=True
                )
            
            logger.info(f"Found {len(chunks_data)} chunks to generate embeddings for")
            
            # Generate embeddings for each chunk and update
            for i, chunk_data in enumerate(chunks_data, start=1):
                logger.debug(f"Generating embedding for chunk {i}/{len(chunks_data)}")
                
                # Generate embedding
                vector = self.embedding_client.generate_embedding(chunk_data['text'])
                
                # Update chunk with embedding
                update_query = """
                MATCH (c:Chunk {id: $chunk_id})
                SET c.vector = $vector
                """
                
                with self.neo4j_client._get_session() as session:
                    session.run(update_query, chunk_id=chunk_data['chunk_id'], vector=vector)
                
                logger.debug(f"Updated chunk {i}/{len(chunks_data)} with embedding")
            
            logger.info(f"Successfully generated embeddings for {len(chunks_data)} chunks")
            
            return ProcessingResult(
                document_id=document_id,
                document_name="",
                chunk_count=len(chunks_data),
                success=True
            )
            
        except Exception as e:
            error_msg = f"Failed to generate embeddings for document {document_id}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ProcessingResult(
                document_id=document_id,
                document_name="",
                chunk_count=0,
                success=False,
                error=error_msg
            )

    def process_document(self, filename: str, content: str, content_hash: Optional[str] = None) -> ProcessingResult:
        """Process a document through the complete pipeline (with embeddings).
        
        This method orchestrates the following steps:
        1. Create Document node in Neo4j
        2. Chunk the text using TextChunker
        3. Generate embeddings for each chunk using EmbeddingClient
        4. Create Chunk nodes with vectors in Neo4j
        5. Create CONTAINS relationships from Document to Chunks
        6. Create NEXT relationships between sequential Chunks
        
        For faster uploads, use process_document_without_embeddings() instead.
        
        Args:
            filename: Name of the document file
            content: Full text content of the document
            content_hash: SHA-256 hash of file content (optional)
            
        Returns:
            ProcessingResult with document ID, name, chunk count, and success status
            
        Raises:
            Exception: If any step in the pipeline fails
        """
        try:
            logger.info(f"Starting document processing for: {filename}")
            
            # Step 1: Create Document node in Neo4j
            logger.debug("Creating Document node in Neo4j")
            document_id = self.neo4j_client.create_document(filename, content, content_hash)
            logger.info(f"Created Document node with ID: {document_id}")
            
            # Step 2: Chunk the text using TextChunker
            logger.debug("Chunking document text")
            
            # Handle both TextChunker and EnhancedTextChunker
            if self.use_enhanced_chunker:
                # EnhancedTextChunker returns List[str]
                chunk_texts = self.text_chunker.chunk_text(content)
                chunk_count = len(chunk_texts)
                logger.info(f"Created {chunk_count} chunks using EnhancedTextChunker")
            else:
                # TextChunker returns List[Chunk]
                chunks = self.text_chunker.chunk(content)
                chunk_count = len(chunks)
                logger.info(f"Created {chunk_count} chunks using TextChunker")
            
            # If no chunks were created (empty document), return early
            if chunk_count == 0:
                logger.warning("No chunks created for empty document")
                return ProcessingResult(
                    document_id=document_id,
                    document_name=filename,
                    chunk_count=0,
                    success=True
                )
            
            # Process each chunk
            chunk_ids = []
            
            if self.use_enhanced_chunker:
                # EnhancedTextChunker: iterate over chunk texts with index
                for chunk_number, chunk_text in enumerate(chunk_texts, start=1):
                    logger.debug(f"Processing chunk {chunk_number}/{chunk_count}")
                    
                    # Step 3: Generate embedding for the chunk
                    logger.debug(f"Generating embedding for chunk {chunk_number}")
                    vector = self.embedding_client.generate_embedding(chunk_text)
                    logger.debug(f"Generated embedding with dimension {len(vector)}")
                    
                    # Step 4: Create Chunk node with vector in Neo4j
                    logger.debug(f"Creating Chunk node for chunk {chunk_number}")
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk_number,
                        fulltext=chunk_text,
                        vector=vector
                    )
                    chunk_ids.append(chunk_id)
                    logger.debug(f"Created Chunk node with ID: {chunk_id}")
                    
                    # Step 5: Create CONTAINS relationship
                    logger.debug(f"Creating CONTAINS relationship for chunk {chunk_number}")
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            else:
                # TextChunker: iterate over Chunk objects
                for chunk in chunks:
                    logger.debug(f"Processing chunk {chunk.chunk_number}/{chunk_count}")
                    
                    # Step 3: Generate embedding for the chunk
                    logger.debug(f"Generating embedding for chunk {chunk.chunk_number}")
                    vector = self.embedding_client.generate_embedding(chunk.text)
                    logger.debug(f"Generated embedding with dimension {len(vector)}")
                    
                    # Step 4: Create Chunk node with vector in Neo4j
                    logger.debug(f"Creating Chunk node for chunk {chunk.chunk_number}")
                    chunk_id = self.neo4j_client.create_chunk(
                        document_id=document_id,
                        chunk_number=chunk.chunk_number,
                        fulltext=chunk.text,
                        vector=vector
                    )
                    chunk_ids.append(chunk_id)
                    logger.debug(f"Created Chunk node with ID: {chunk_id}")
                    
                    # Step 5: Create CONTAINS relationship
                    logger.debug(f"Creating CONTAINS relationship for chunk {chunk.chunk_number}")
                    self.neo4j_client.create_contains_relationship(document_id, chunk_id)
            
            # Step 6: Create NEXT relationships between sequential chunks
            logger.debug("Creating NEXT relationships between chunks")
            for i in range(len(chunk_ids) - 1):
                from_chunk_id = chunk_ids[i]
                to_chunk_id = chunk_ids[i + 1]
                logger.debug(f"Creating NEXT relationship: chunk {i+1} -> chunk {i+2}")
                self.neo4j_client.create_next_relationship(from_chunk_id, to_chunk_id)
            
            logger.info(f"Successfully processed document: {filename} with {chunk_count} chunks")
            
            return ProcessingResult(
                document_id=document_id,
                document_name=filename,
                chunk_count=chunk_count,
                success=True
            )
            
        except Exception as e:
            error_msg = f"Failed to process document {filename}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return ProcessingResult(
                document_id="",
                document_name=filename,
                chunk_count=0,
                success=False,
                error=error_msg
            )
