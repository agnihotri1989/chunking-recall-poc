from typing import Literal
from pydantic import BaseModel

ChunkStrategy = Literal["fixed", "semantic", "hierarchical"]


class ParentChunk(BaseModel):
    parent_id: str
    section_title: str
    text: str

class ChildChunk(BaseModel):
    """Qdrant Cloud mein vector ban kar yahi save hota hai."""
    chunk_id: str
    strategy: ChunkStrategy
    text: str
    # Hierarchical strategy mein child ko uske parent se jodne ke liye:
    parent_id: str | None = None
    section_title: str | None = None
    parent_text: str | None = None

class SearchHit(BaseModel):
    strategy: ChunkStrategy
    score: float
    matched_text: str
    returned_context: str
    section_title: str | None = None