"""
Milvus vector database connection and collection management.

Uses pymilvus SDK for Milvus v2.4+ standalone mode.
"""

from typing import List, Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
    utility,
)

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Milvus alias for connection management
MILVUS_ALIAS = "default"

# Collection singleton
_collection: Optional[Collection] = None


def _get_collection_schema() -> CollectionSchema:
    """Build the document chunks collection schema.

    Fields:
        - id: INT64 auto-increment primary key
        - chunk_text: VARCHAR(8192) — the chunk content
        - embedding: FLOAT_VECTOR(1024) — BGE-M3 embedding
        - document_id: INT64 — FK to MySQL documents table
        - chunk_index: INT32 — position within document
        - source: VARCHAR(512) — document title/path
        - category: VARCHAR(64) — optional category label
        - created_at: INT64 — unix timestamp of indexing
    """
    settings = get_settings()
    milvus_config = settings.milvus

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(
            name="chunk_text",
            dtype=DataType.VARCHAR,
            max_length=8192,
            description="The chunk text content",
        ),
        FieldSchema(
            name="embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=milvus_config.dim,
            description="BGE-M3 embedding vector",
        ),
        FieldSchema(
            name="document_id",
            dtype=DataType.INT64,
            description="FK to MySQL documents.id",
        ),
        FieldSchema(
            name="chunk_index",
            dtype=DataType.INT32,
            description="Chunk position within the source document",
        ),
        FieldSchema(
            name="source",
            dtype=DataType.VARCHAR,
            max_length=512,
            description="Original document title or path",
        ),
        FieldSchema(
            name="category",
            dtype=DataType.VARCHAR,
            max_length=64,
            description="Category label if available",
        ),
        FieldSchema(
            name="created_at",
            dtype=DataType.INT64,
            description="Unix timestamp of indexing",
        ),
    ]

    return CollectionSchema(
        fields=fields,
        description="Enterprise RAG document chunks with BGE-M3 embeddings",
        enable_dynamic_field=False,
    )


def _build_index_params() -> dict:
    """Build index parameters based on config."""
    settings = get_settings()
    milvus_config = settings.milvus

    if milvus_config.index_type == "HNSW":
        return {
            "index_type": "HNSW",
            "metric_type": milvus_config.metric_type,
            "params": milvus_config.index_params,
        }
    elif milvus_config.index_type == "IVF_FLAT":
        return {
            "index_type": "IVF_FLAT",
            "metric_type": milvus_config.metric_type,
            "params": {"nlist": milvus_config.index_params.get("nlist", 1024)},
        }
    else:
        raise ValueError(f"Unsupported index type: {milvus_config.index_type}")


def _build_search_params() -> dict:
    """Build search parameters based on config."""
    settings = get_settings()
    milvus_config = settings.milvus

    if milvus_config.index_type == "HNSW":
        return {"metric_type": milvus_config.metric_type, "params": {"ef": milvus_config.search_params.get("ef", 64)}}
    elif milvus_config.index_type == "IVF_FLAT":
        return {"metric_type": milvus_config.metric_type, "params": {"nprobe": milvus_config.search_params.get("nprobe", 16)}}
    else:
        return {"metric_type": milvus_config.metric_type, "params": {}}


async def init_milvus() -> None:
    """Initialize Milvus connection and ensure collection exists.

    Call once at application startup.
    Creates the collection and index if they don't exist.
    """
    global _collection

    settings = get_settings()
    milvus_config = settings.milvus

    # Connect to Milvus
    connections.connect(
        alias=MILVUS_ALIAS,
        host=milvus_config.host,
        port=milvus_config.port,
    )

    logger.info(
        "Milvus connected",
        host=milvus_config.host,
        port=milvus_config.port,
    )

    # Check if collection exists
    collection_name = milvus_config.collection_name

    if utility.has_collection(collection_name, using=MILVUS_ALIAS):
        _collection = Collection(name=collection_name, using=MILVUS_ALIAS)
        logger.info("Milvus collection loaded", name=collection_name)

        # Load collection into memory for search
        _collection.load()
        logger.info("Milvus collection loaded into memory", name=collection_name)
    else:
        # Create new collection
        schema = _get_collection_schema()
        _collection = Collection(name=collection_name, schema=schema, using=MILVUS_ALIAS)
        logger.info("Milvus collection created", name=collection_name)

        # Create index on embedding field
        index_params = _build_index_params()
        _collection.create_index(field_name="embedding", index_params=index_params)
        logger.info(
            "Milvus index created",
            name=collection_name,
            index_type=milvus_config.index_type,
        )

        # Load into memory
        _collection.load()

    logger.info("Milvus ready for queries")


async def close_milvus() -> None:
    """Close Milvus connection.

    Call at application shutdown.
    """
    global _collection
    if _collection:
        try:
            _collection.release()
        except Exception:
            pass
        _collection = None

    try:
        connections.disconnect(MILVUS_ALIAS)
    except Exception:
        pass

    logger.info("Milvus disconnected")


def get_collection() -> Collection:
    """Get the Milvus collection instance.

    Returns:
        Milvus Collection object.

    Raises:
        RuntimeError: If Milvus not initialized.
    """
    global _collection
    if _collection is None:
        raise RuntimeError("Milvus not initialized. Call init_milvus() first.")
    return _collection


def get_search_params() -> dict:
    """Get search parameters from config."""
    return _build_search_params()


# --- Data insertion helpers ---


def insert_chunks(chunks_data: List[dict]) -> List[int]:
    """Insert chunk data into Milvus.

    Args:
        chunks_data: List of dicts with keys matching the collection schema:
            chunk_text, embedding, document_id, chunk_index, source, category, created_at

    Returns:
        List of inserted primary key IDs.
    """
    collection = get_collection()
    result = collection.insert(chunks_data)
    collection.flush()
    return result.primary_keys


def delete_by_document_ids(document_ids: List[int]) -> None:
    """Delete all chunks belonging to given document IDs.

    Args:
        document_ids: List of MySQL document IDs to remove.
    """
    collection = get_collection()
    expr = f"document_id in {document_ids}"
    collection.delete(expr)
    collection.flush()
    logger.info("Deleted chunks from Milvus", document_ids=document_ids)
