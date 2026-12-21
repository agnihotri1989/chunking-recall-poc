import os
import uuid
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from chunking_recall_poc.chunkers import ChildChunk, ChunkStrategy, SearchHit

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
COLLECTION_NAME = "chunking_recall_poc"

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY"]

_gemini = genai.Client()


def embed_texts(texts: list[str], task_type: TaskType = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Batch mein saare texts ko Gemini Cloud se 768-dim vectors mein badalta hai."""
    response = _gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return [list(item.values) for item in response.embeddings]


class QdrantChunkStore:
    def __init__(self) -> None:
        self._client = QdrantClient(
            url=os.environ["QDRANT_URL"],
            api_key=os.environ["QDRANT_API_KEY"],
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION_NAME):
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
            # Strategy filter ('fixed', 'semantic', 'hierarchical') ke liye payload index
            self._client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="strategy",
                field_schema=PayloadSchemaType.KEYWORD,
            )

    def index_chunks(self, chunks: list[ChildChunk]) -> None:
        if not chunks:
            return
        vectors = embed_texts([c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=vector,
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query: str, strategy: ChunkStrategy, top_k: int = 1) -> list[SearchHit]:
        query_vec = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        response = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            query_filter=Filter(
                must=[FieldCondition(key="strategy", match=MatchValue(value=strategy))]
            ),
            limit=top_k,
        )

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            matched_text = str(payload.get("text", ""))
            # Hierarchical strategy mein chhota child match hota hai, par poora Parent return hota hai!
            returned_context = str(payload.get("parent_text") or matched_text)
            hits.append(
                SearchHit(
                    strategy=strategy,
                    score=round(float(point.score), 4),
                    matched_text=matched_text,
                    returned_context=returned_context,
                    section_title=payload.get("section_title"),
                )
            )
        return hits