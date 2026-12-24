from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any
from .models import PageData, LinkSuggestion


class BaseVectorizer(ABC):
    """Абстрактный базовый класс для векторизаторов."""
    
    @abstractmethod
    async def vectorize(self, pages: List[PageData]) -> List[PageData]:
        """Обогащает страницы эмбеддингами."""
        pass
    
    @abstractmethod
    async def get_embedding(self, text: str) -> List[float]:
        """Получить эмбеддинг для одного текста."""
        pass


class BaseGraphStorage(ABC):
    """Абстрактный класс для графового хранилища."""
    
    @abstractmethod
    async def add_node(self, page: PageData) -> None:
        """Добавить узел в граф."""
        pass
    
    @abstractmethod
    async def add_edge(self, source_url: str, target_url: str, weight: float) -> None:
        """Добавить ребро в граф."""
        pass
    
    @abstractmethod
    async def get_similar_pages(self, url: str, top_k: int) -> List[Tuple[str, float]]:
        """Получить похожие страницы."""
        pass


class BaseAnchorGenerator(ABC):
    """Абстрактный класс для генерации анкоров."""
    
    @abstractmethod
    async def generate_anchor(
        self,
        source_page: PageData,
        target_page: PageData,
        similarity_score: float
    ) -> Tuple[str, str]:
        """
        Генерирует анкор для ссылки.
        Возвращает (anchor_text, method_used)
        """
        pass
