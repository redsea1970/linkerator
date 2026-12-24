from typing import Optional, List
from pydantic import BaseModel, Field, HttpUrl


class PageData(BaseModel):
    """Модель данных веб-страницы."""
    url: HttpUrl
    h1: Optional[str] = None
    content: str = Field(..., max_length=5000)
    embedding: Optional[List[float]] = None
    
    class Config:
        arbitrary_types_allowed = True


class LinkSuggestion(BaseModel):
    """Модель предложения для перелинковки."""
    source_url: HttpUrl
    target_url: HttpUrl
    anchor_text: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    method_generated: str = Field(..., pattern="^(embedding|llm|fallback)$")
    
    class Config:
        json_schema_extra = {
            "example": {
                "source_url": "https://example.com/blog/post1",
                "target_url": "https://example.com/blog/post2",
                "anchor_text": "узнайте больше о машинном обучении",
                "similarity_score": 0.85,
                "method_generated": "llm"
            }
        }
