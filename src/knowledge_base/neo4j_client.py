"""Neo4j client for database operations."""

from typing import Optional, List
from datetime import datetime
import uuid
import logging
from neo4j import GraphDatabase, Driver, Session
from .config import Neo4jConfig
from .models import Document, SearchResult

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Client for interacting with Neo4j database."""

    def __init__(self, config: Neo4jConfig):
        """Initialize Neo4j client with configuration.
        
        Args:
            config: Neo4j connection configuration
        """
        self.config = config
        self._driver: Optional[Driver] = None

    def connect(self) -> None:
        """Establish connection to Neo4j database.
        
        Connects to the Neo4j database using the configured URI and credentials.
        
        Raises:
            Exception: If connection fails
        """
        if self._driver is not None:
            return  # Already connected
        
        self._driver = GraphDatabase.driver(
            self.config.uri,
            auth=(self.config.username, self.config.password)
        )
        
        # Verify connectivity
        self._driver.verify_connectivity()

    def disconnect(self) -> None:
        """Close connection to Neo4j database.
        
        Safely closes the driver connection if it exists.
        """
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    @property
    def driver(self) -> Driver:
        """Get the Neo4j driver instance.
        
        Returns:
            The Neo4j driver
            
        Raises:
            RuntimeError: If not connected
        """
        if self._driver is None:
            raise RuntimeError("Not connected to Neo4j. Call connect() first.")
        return self._driver

    def _get_session(self) -> Session:
        """Get a new database session.
        
        Returns:
            A new Neo4j session
            
        Raises:
            RuntimeError: If not connected
        """
        return self.driver.session(database=self.config.database)

    # Document operations (to be implemented in task 2.2)
    def create_document(self, name: str, fulltext: str, content_hash: Optional[str] = None) -> str:
        """Create a Document node in Neo4j.
        
        Args:
            name: Document filename
            fulltext: Complete document text
            content_hash: SHA-256 hash of file content (optional)
            
        Returns:
            Document ID (UUID)
        """
        # Generate a unique ID for the document
        doc_id = str(uuid.uuid4())
        
        # Create the document node with current timestamp
        query = """
        CREATE (d:Document {
            id: $id,
            name: $name,
            fulltext: $fulltext,
            content_hash: $content_hash,
            createdAt: datetime()
        })
        RETURN d.id as id
        """
        
        with self._get_session() as session:
            result = session.run(
                query, 
                id=doc_id, 
                name=name, 
                fulltext=fulltext,
                content_hash=content_hash if content_hash is not None else ""
            )
            record = result.single()
            return record["id"]

    def get_document_by_id(self, id: str) -> Optional[Document]:
        """Retrieve a Document node by ID.
        
        Args:
            id: Document UUID
            
        Returns:
            Document object if found, None otherwise
        """
        query = """
        MATCH (d:Document {id: $id})
        RETURN d.id as id, d.name as name, d.fulltext as fulltext, 
               d.createdAt as created_at, d.content_hash as content_hash
        """
        
        with self._get_session() as session:
            result = session.run(query, id=id)
            record = result.single()
            
            if record is None:
                return None
            
            # Convert Neo4j datetime to Python datetime
            created_at = record["created_at"]
            if hasattr(created_at, 'to_native'):
                created_at = created_at.to_native()
            
            return Document(
                id=record["id"],
                name=record["name"],
                fulltext=record["fulltext"],
                created_at=created_at,
                content_hash=record.get("content_hash")
            )

    # Chunk operations
    def create_chunk(
        self, document_id: str, chunk_number: int, fulltext: str, vector: List[float]
    ) -> str:
        """Create a Chunk node in Neo4j.
        
        Args:
            document_id: Parent document UUID
            chunk_number: Sequential chunk number (1-based)
            fulltext: Chunk text content
            vector: Embedding vector
            
        Returns:
            Chunk ID (UUID)
        """
        # Generate a unique ID for the chunk
        chunk_id = str(uuid.uuid4())
        
        # Create the chunk node with current timestamp
        query = """
        CREATE (c:Chunk {
            id: $id,
            chunkNumber: $chunk_number,
            fulltext: $fulltext,
            vector: $vector,
            createdAt: datetime()
        })
        RETURN c.id as id
        """
        
        with self._get_session() as session:
            result = session.run(
                query,
                id=chunk_id,
                chunk_number=chunk_number,
                fulltext=fulltext,
                vector=vector
            )
            record = result.single()
            return record["id"]

    def create_contains_relationship(self, document_id: str, chunk_id: str) -> None:
        """Create CONTAINS relationship from Document to Chunk.
        
        Args:
            document_id: Document UUID
            chunk_id: Chunk UUID
        """
        query = """
        MATCH (d:Document {id: $document_id})
        MATCH (c:Chunk {id: $chunk_id})
        CREATE (d)-[:CONTAINS]->(c)
        """
        
        with self._get_session() as session:
            session.run(query, document_id=document_id, chunk_id=chunk_id)

    def create_next_relationship(self, from_chunk_id: str, to_chunk_id: str) -> None:
        """Create NEXT relationship between sequential chunks.
        
        Args:
            from_chunk_id: Source chunk UUID
            to_chunk_id: Target chunk UUID
        """
        query = """
        MATCH (c1:Chunk {id: $from_chunk_id})
        MATCH (c2:Chunk {id: $to_chunk_id})
        CREATE (c1)-[:NEXT]->(c2)
        """
        
        with self._get_session() as session:
            session.run(query, from_chunk_id=from_chunk_id, to_chunk_id=to_chunk_id)

    # Index operations
    def create_indexes(self) -> None:
        """Create required indexes for search operations.
        
        Creates:
        - Fulltext index on Chunk.fulltext for BM25 search
        - Vector index on Chunk.vector for similarity search
        - Index on Document.name for filename duplicate lookups
        - Index on Document.content_hash for content duplicate lookups
        
        This method is idempotent - it will not fail if indexes already exist.
        """
        with self._get_session() as session:
            # Create fulltext index for BM25 search
            try:
                session.run("""
                    CREATE FULLTEXT INDEX chunk_fulltext_index IF NOT EXISTS
                    FOR (c:Chunk) ON EACH [c.fulltext]
                """)
            except Exception as e:
                # Index might already exist, check if it's that error
                if "already exists" not in str(e).lower() and "equivalent" not in str(e).lower():
                    raise
            
            # Create vector index for similarity search
            # Vector dimensions: 4096 (qwen3-embedding model)
            # Similarity function: cosine
            try:
                session.run("""
                    CREATE VECTOR INDEX chunk_vector_index IF NOT EXISTS
                    FOR (c:Chunk) ON c.vector
                    OPTIONS {indexConfig: {
                        `vector.dimensions`: 4096,
                        `vector.similarity_function`: 'cosine'
                    }}
                """)
            except Exception as e:
                # Index might already exist, check if it's that error
                if "already exists" not in str(e).lower() and "equivalent" not in str(e).lower():
                    raise
            
            # Create index on Document.name for filename duplicate lookups
            try:
                session.run("""
                    CREATE INDEX document_name_index IF NOT EXISTS
                    FOR (d:Document) ON (d.name)
                """)
            except Exception as e:
                # Index might already exist, check if it's that error
                if "already exists" not in str(e).lower() and "equivalent" not in str(e).lower():
                    raise
            
            # Create index on Document.content_hash for content duplicate lookups
            try:
                session.run("""
                    CREATE INDEX document_content_hash_index IF NOT EXISTS
                    FOR (d:Document) ON (d.content_hash)
                """)
            except Exception as e:
                # Index might already exist, check if it's that error
                if "already exists" not in str(e).lower() and "equivalent" not in str(e).lower():
                    raise

    # Search operations (to be implemented in task 8)
    def bm25_search(self, query: str, limit: int) -> List[SearchResult]:
        """Execute BM25 full-text search.
        
        Args:
            query: Search query text
            limit: Maximum number of results
            
        Returns:
            List of search results with BM25 scores
        """
        # Use Neo4j fulltext index for BM25 search
        # The query searches the chunk_fulltext_index and returns chunks with their scores
        cypher_query = """
        CALL db.index.fulltext.queryNodes('chunk_fulltext_index', $search_query)
        YIELD node, score
        MATCH (d:Document)-[:CONTAINS]->(node)
        RETURN node.id as chunk_id,
               d.id as document_id,
               d.name as document_name,
               node.chunkNumber as chunk_number,
               node.fulltext as text,
               score
        ORDER BY score DESC
        LIMIT $limit
        """
        
        with self._get_session() as session:
            result = session.run(cypher_query, search_query=query, limit=limit)
            
            search_results = []
            for record in result:
                search_result = SearchResult(
                    chunk_id=record["chunk_id"],
                    document_name=record["document_name"],
                    chunk_number=record["chunk_number"],
                    text=record["text"],
                    score=record["score"],
                    bm25_score=record["score"],
                    document_id=record["document_id"]
                )
                search_results.append(search_result)
            
            return search_results

    def vector_search(self, query_vector: List[float], limit: int) -> List[SearchResult]:
        """Execute vector similarity search.
        
        Args:
            query_vector: Query embedding vector
            limit: Maximum number of results
            
        Returns:
            List of search results with similarity scores
            
        Note:
            - Chunks with empty vectors are excluded from results
            - Returns empty list if no chunks have embeddings
        """
        # Use Neo4j vector index for similarity search
        # The query uses the chunk_vector_index to find similar vectors using cosine similarity
        # Filter out chunks with empty vectors (size(c.vector) > 0)
        cypher_query = """
        CALL db.index.vector.queryNodes('chunk_vector_index', $limit, $query_vector)
        YIELD node, score
        WHERE size(node.vector) > 0
        MATCH (d:Document)-[:CONTAINS]->(node)
        RETURN node.id as chunk_id,
               d.id as document_id,
               d.name as document_name,
               node.chunkNumber as chunk_number,
               node.fulltext as text,
               score
        ORDER BY score DESC
        """
        
        with self._get_session() as session:
            try:
                result = session.run(cypher_query, query_vector=query_vector, limit=limit)
                
                search_results = []
                for record in result:
                    search_result = SearchResult(
                        chunk_id=record["chunk_id"],
                        document_name=record["document_name"],
                        chunk_number=record["chunk_number"],
                        text=record["text"],
                        score=record["score"],
                        vector_score=record["score"],
                        document_id=record["document_id"]
                    )
                    search_results.append(search_result)
                
                return search_results
            except Exception as e:
                # If vector search fails (e.g., no vectors in index), return empty list
                logger.warning(f"Vector search failed, returning empty results: {e}")
                return []
