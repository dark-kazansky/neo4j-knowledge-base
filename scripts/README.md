# Database Migration Scripts

This directory contains database migration scripts for the Knowledge Base system.

## Available Migrations

### migrate_add_content_hash.py

**Purpose**: Adds the `content_hash` field to existing Document nodes and creates indexes for efficient duplicate detection.

**What it does**:
1. Adds `content_hash` field to all existing Document nodes (initialized to empty string)
2. Creates index on `Document.name` for filename-based duplicate lookups
3. Creates index on `Document.content_hash` for content-based duplicate lookups
4. Verifies that the migration was successful

**Usage**:
```bash
python scripts/migrate_add_content_hash.py
```

**Requirements**:
- Neo4j database must be running
- Environment variables must be configured (see `.env.example`)
- Python dependencies must be installed (`pip install -r requirements.txt`)

**Idempotency**: This script is idempotent and can be run multiple times safely. It will:
- Only add `content_hash` field to documents that don't have it
- Skip index creation if indexes already exist
- Not fail if run multiple times

**Notes**:
- Existing documents will have `content_hash` set to empty string initially
- Content hashes will be computed and stored when documents are re-uploaded or when the upload handler is implemented
- The migration does not compute hashes for existing documents because it would require access to the original file content

**Verification**:
After running the migration, you can verify it worked by running:
```bash
python verify_content_hash_migration.py
```

## Migration Best Practices

1. **Backup First**: Always backup your Neo4j database before running migrations
2. **Test Environment**: Test migrations in a development environment first
3. **Check Logs**: Review the migration output for any errors or warnings
4. **Verify Results**: Use verification scripts to confirm migrations completed successfully
5. **Document Changes**: Update this README when adding new migrations

## Rollback

If you need to rollback the content_hash migration:

```cypher
// Remove content_hash field from all documents
MATCH (d:Document)
REMOVE d.content_hash

// Drop indexes
DROP INDEX document_name_index IF EXISTS
DROP INDEX document_content_hash_index IF EXISTS
```

**Warning**: Rollback will remove the content_hash field and indexes. Any duplicate detection functionality will stop working.
