#!/usr/bin/env python3
"""Migration script to add content_hash field to existing Document nodes.

This script:
1. Adds content_hash field to all existing Document nodes (set to empty string initially)
2. Creates indexes on filename and content_hash for efficient duplicate lookups

Usage:
    python scripts/migrate_add_content_hash.py
"""

import sys
import os
from pathlib import Path

# Add src directory to path so we can import knowledge_base modules
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from knowledge_base.config import Neo4jConfig
from knowledge_base.neo4j_client import Neo4jClient


def migrate_add_content_hash(neo4j_client: Neo4jClient) -> None:
    """Add content_hash field to existing Document nodes and create indexes.
    
    Args:
        neo4j_client: Connected Neo4j client instance
    """
    print("Starting migration: Adding content_hash field to Document nodes...")
    
    with neo4j_client._get_session() as session:
        # Step 1: Add content_hash field to existing Document nodes
        # Set to empty string initially - will be populated when documents are re-uploaded
        print("  - Adding content_hash field to existing Document nodes...")
        result = session.run("""
            MATCH (d:Document)
            WHERE d.content_hash IS NULL
            SET d.content_hash = ''
            RETURN count(d) as updated_count
        """)
        record = result.single()
        updated_count = record["updated_count"] if record else 0
        print(f"    ✓ Updated {updated_count} Document nodes with content_hash field")
        
        # Step 2: Create index on filename (name field)
        print("  - Creating index on Document.name (filename)...")
        try:
            session.run("""
                CREATE INDEX document_name_index IF NOT EXISTS
                FOR (d:Document) ON (d.name)
            """)
            print("    ✓ Index on Document.name created successfully")
        except Exception as e:
            if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                print("    ✓ Index on Document.name already exists")
            else:
                print(f"    ✗ Error creating index on Document.name: {e}")
                raise
        
        # Step 3: Create index on content_hash
        print("  - Creating index on Document.content_hash...")
        try:
            session.run("""
                CREATE INDEX document_content_hash_index IF NOT EXISTS
                FOR (d:Document) ON (d.content_hash)
            """)
            print("    ✓ Index on Document.content_hash created successfully")
        except Exception as e:
            if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                print("    ✓ Index on Document.content_hash already exists")
            else:
                print(f"    ✗ Error creating index on Document.content_hash: {e}")
                raise
    
    print("\n✓ Migration completed successfully!")
    print("\nNote: Existing documents have content_hash set to empty string.")
    print("Content hashes will be computed and stored when documents are re-uploaded.")


def verify_migration(neo4j_client: Neo4jClient) -> None:
    """Verify that the migration was successful.
    
    Args:
        neo4j_client: Connected Neo4j client instance
    """
    print("\nVerifying migration...")
    
    with neo4j_client._get_session() as session:
        # Check if content_hash field exists on Document nodes
        result = session.run("""
            MATCH (d:Document)
            RETURN count(d) as total_docs,
                   count(d.content_hash) as docs_with_hash
        """)
        record = result.single()
        if record:
            total_docs = record["total_docs"]
            docs_with_hash = record["docs_with_hash"]
            print(f"  - Total Document nodes: {total_docs}")
            print(f"  - Documents with content_hash field: {docs_with_hash}")
            
            if total_docs == docs_with_hash:
                print("    ✓ All documents have content_hash field")
            else:
                print(f"    ✗ Warning: {total_docs - docs_with_hash} documents missing content_hash field")
        
        # Check if indexes exist
        result = session.run("SHOW INDEXES")
        indexes = [record["name"] for record in result]
        
        if "document_name_index" in indexes:
            print("  ✓ Index on Document.name exists")
        else:
            print("  ✗ Warning: Index on Document.name not found")
        
        if "document_content_hash_index" in indexes:
            print("  ✓ Index on Document.content_hash exists")
        else:
            print("  ✗ Warning: Index on Document.content_hash not found")
    
    print("\n✓ Verification completed!")


def main():
    """Main entry point for the migration script."""
    print("=" * 70)
    print("Migration: Add content_hash field to Document nodes")
    print("=" * 70)
    print()
    
    # Load configuration
    try:
        neo4j_config = Neo4jConfig.from_env()
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        sys.exit(1)
    
    # Connect to Neo4j
    neo4j_client = Neo4jClient(neo4j_config)
    try:
        print("Connecting to Neo4j...")
        neo4j_client.connect()
        print("  ✓ Connected to Neo4j successfully\n")
        
        # Run migration
        migrate_add_content_hash(neo4j_client)
        
        # Verify migration
        verify_migration(neo4j_client)
        
    except Exception as e:
        print(f"\n✗ Migration failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Disconnect from Neo4j
        neo4j_client.disconnect()
        print("\nDisconnected from Neo4j")
    
    print("\n" + "=" * 70)
    print("Migration completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
