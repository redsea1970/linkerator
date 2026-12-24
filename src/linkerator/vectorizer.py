import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import asyncio
from functools import partial

from .models import PageData
from .interfaces import BaseVectorizer
from .config import settings
from .logger import get_logger


logger = get_logger(__name__)


class SentenceTransformerEmbedder(BaseVectorizer):
    """
    Векторизатор на основе Sentence Transformers.
    Использует all-MiniLM-L6-v2 по умолчанию.
    """
    
    def __init__(self, model_name: str = settings.embedding_model):
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        logger.info("initializing_embedder", model=model_name)
    
    def _lazy_load_model(self) -> SentenceTransformer:
        """Ленивая загрузка модели."""
        if self._model is None:
            logger.debug("loading_model", model=self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    async def get_embedding(self, text: str) -> List[float]:
        """
        Получить эмбеддинг для одного текста.
        Выполняется в thread pool из-за блокирующих операций numpy.
        """
        model = self._lazy_load_model()
        
        # Запускаем в thread pool, чтобы не блокировать event loop
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            partial(model.encode, text, normalize_embeddings=True)
        )
        
        return embedding.tolist()
    
    async def vectorize(self, pages: List[PageData]) -> List[PageData]:
        """
        Обогащает список страниц эмбеддингами.
        
        Args:
            pages: Список страниц для векторизации
            
        Returns:
            List[PageData]: Страницы с заполненными эмбеддингами
        """
        if not pages:
            return pages
        
        logger.info(
            "starting_vectorization",
            pages_count=len(pages),
            model=self.model_name
        )
        
        # Подготавливаем тексты для векторизации
        texts = []
        for page in pages:
            # Используем H1 + контент для лучшего семантического представления
            combined_text = f"{page.h1 or ''} {page.content}".strip()
            texts.append(combined_text[:512])  # Ограничиваем длину
        
        # Получаем эмбеддинги
        model = self._lazy_load_model()
        loop = asyncio.get_event_loop()
        
        embeddings = await loop.run_in_executor(
            None,
            partial(
                model.encode,
                texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )
        )
        
        # Обогащаем страницы
        enriched_pages = []
        for page, embedding in zip(pages, embeddings):
            page.embedding = embedding.tolist()
            enriched_pages.append(page)
        
        logger.info(
            "vectorization_completed",
            pages_count=len(enriched_pages),
            embedding_dimension=len(embeddings[0]) if len(embeddings) > 0 else 0
        )
        
        return enriched_pages
