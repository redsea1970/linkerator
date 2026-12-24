import numpy as np
from typing import List, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
import asyncio
from collections import defaultdict

from .models import PageData
from .config import settings
from .logger import get_logger


logger = get_logger(__name__)


class SemanticGraphBuilder:
    """
    Строит семантический граф на основе косинусной близости эмбеддингов.
    Использует векторизованные операции numpy для эффективности.
    """
    
    def __init__(
        self,
        top_k: int = settings.similarity_top_k,
        threshold: float = settings.similarity_threshold
    ):
        self.top_k = top_k
        self.threshold = threshold
        
    def build_graph(
        self,
        pages: List[PageData]
    ) -> List[Tuple[PageData, PageData, float]]:
        """
        Строит граф семантических связей между страницами.
        
        Args:
            pages: Список страниц с эмбеддингами
            
        Returns:
            List[Tuple[PageData, PageData, float]]: Список ребер графа
            с указанием страниц и веса связи
        """
        if not pages:
            logger.warning("no_pages_to_build_graph")
            return []
        
        # Фильтруем страницы без эмбеддингов
        valid_pages = [p for p in pages if p.embedding is not None]
        if len(valid_pages) != len(pages):
            logger.warning(
                "pages_without_embeddings",
                count=len(pages) - len(valid_pages)
            )
        
        if len(valid_pages) < 2:
            logger.warning("insufficient_pages_for_graph", count=len(valid_pages))
            return []
        
        logger.info(
            "building_semantic_graph",
            pages_count=len(valid_pages),
            top_k=self.top_k
        )
        
        # Создаем матрицу эмбеддингов (n_pages x embedding_dim)
        embeddings = np.array([p.embedding for p in valid_pages])
        
        # Вычисляем матрицу косинусных сходств (n_pages x n_pages)
        # Для нормализованных векторов косинусное сходство = скалярное произведение
        similarity_matrix = cosine_similarity(embeddings)
        
        # Находим топ-K соседей для каждой страницы
        edges = []
        
        for i, source_page in enumerate(valid_pages):
            # Получаем сходства для текущей страницы
            similarities = similarity_matrix[i]
            
            # Сортируем индексы по убыванию сходства
            # Исключаем саму страницу (i)
            sorted_indices = np.argsort(similarities)[::-1]
            sorted_indices = sorted_indices[sorted_indices != i]
            
            # Берем топ-K
            top_indices = sorted_indices[:self.top_k]
            
            for j in top_indices:
                similarity = similarities[j]
                
                # Применяем порог
                if similarity >= self.threshold:
                    target_page = valid_pages[j]
                    edges.append((source_page, target_page, float(similarity)))
        
        logger.info(
            "graph_built",
            edges_count=len(edges),
            average_edges_per_page=len(edges) / len(valid_pages) if valid_pages else 0
        )
        
        return edges
