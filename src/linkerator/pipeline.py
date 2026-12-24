import json
from typing import List, Dict, Any
from datetime import datetime
import asyncio
from pathlib import Path

from .models import PageData, LinkSuggestion
from .crawler import AsyncSiteCrawler
from .vectorizer import SentenceTransformerEmbedder
from .graph_engine import SemanticGraphBuilder
from .anchor_generator import SmartAnchorGenerator
from .interfaces import (
    BaseVectorizer,
    BaseAnchorGenerator
)
from .config import settings
from .logger import get_logger, setup_logging


logger = get_logger(__name__)


class LinkeratorAgent:
    """
    Главный оркестратор AI-агента Linkerator.
    Координирует работу всех модулей для семантической перелинковки.
    """
    
    def __init__(
        self,
        crawler: Optional[AsyncSiteCrawler] = None,
        vectorizer: Optional[BaseVectorizer] = None,
        graph_builder: Optional[SemanticGraphBuilder] = None,
        anchor_generator: Optional[BaseAnchorGenerator] = None
    ):
        # Настраиваем логирование
        setup_logging()
        
        # Внедрение зависимостей с значениями по умолчанию
        self.crawler = crawler or AsyncSiteCrawler()
        self.vectorizer = vectorizer or SentenceTransformerEmbedder()
        self.graph_builder = graph_builder or SemanticGraphBuilder()
        self.anchor_generator = anchor_generator or SmartAnchorGenerator()
        
        logger.info(
            "linkerator_agent_initialized",
            crawler_type=type(self.crawler).__name__,
            vectorizer_type=type(self.vectorizer).__name__,
            graph_builder_type=type(self.graph_builder).__name__,
            anchor_generator_type=type(self.anchor_generator).__name__
        )
    
    async def run(
        self,
        start_url: str,
        output_file: Optional[Path] = None
    ) -> List[LinkSuggestion]:
        """
        Запускает полный пайплайн семантической перелинковки.
        
        Args:
            start_url: Начальный URL для краулинга
            output_file: Опциональный файл для сохранения результатов
            
        Returns:
            List[LinkSuggestion]: Список предложений по перелинковке
        """
        logger.info("starting_linkerator_pipeline", start_url=start_url)
        start_time = datetime.now()
        
        try:
            # Шаг 1: Краулинг
            logger.info("step_1_crawling")
            pages = await self.crawler.crawl(start_url)
            
            if not pages:
                logger.error("no_pages_crawled")
                return []
            
            logger.info("crawling_completed", pages_count=len(pages))
            
            # Шаг 2: Векторизация
            logger.info("step_2_vectorization")
            pages_with_embeddings = await self.vectorizer.vectorize(pages)
            
            # Шаг 3: Построение графа
            logger.info("step_3_graph_building")
            edges = self.graph_builder.build_graph(pages_with_embeddings)
            
            if not edges:
                logger.warning("no_edges_generated")
                return []
            
            # Шаг 4: Генерация анкоров
            logger.info("step_4_anchor_generation", edges_count=len(edges))
            suggestions = await self._generate_suggestions(edges)
            
            # Аггрегация результатов
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Статистика
            methods_count = {}
            for s in suggestions:
                methods_count[s.method_generated] = methods_count.get(s.method_generated, 0) + 1
            
            logger.info(
                "pipeline_completed",
                suggestions_count=len(suggestions),
                execution_time_seconds=round(execution_time, 2),
                methods_used=methods_count,
                average_similarity=sum(s.similarity_score for s in suggestions) / len(suggestions)
                if suggestions else 0
            )
            
            # Сохраняем результаты если указан файл
            if output_file:
                await self._save_results(suggestions, output_file, {
                    "execution_time": execution_time,
                    "pages_crawled": len(pages),
                    "methods_count": methods_count
                })
            
            return suggestions
            
        except Exception as e:
            logger.error(
                "pipeline_failed",
                error=str(e),
                exc_info=True
            )
            raise
    
    async def _generate_suggestions(
        self,
        edges: List[tuple]
    ) -> List[LinkSuggestion]:
        """
        Генерирует предложения по перелинковке для каждого ребра графа.
        """
        suggestions = []
        
        for source_page, target_page, similarity in edges:
            # Генерируем анкор
            anchor_text, method = await self.anchor_generator.generate_anchor(
                source_page,
                target_page,
                similarity
            )
            
            # Создаем предложение
            suggestion = LinkSuggestion(
                source_url=source_page.url,
                target_url=target_page.url,
                anchor_text=anchor_text,
                similarity_score=similarity,
                method_generated=method
            )
            
            suggestions.append(suggestion)
            
            logger.debug(
                "suggestion_generated",
                source_url=str(suggestion.source_url),
                target_url=str(suggestion.target_url),
                anchor=anchor_text[:50],
                method=method,
                similarity=similarity
            )
        
        return suggestions
    
    async def _save_results(
        self,
        suggestions: List[LinkSuggestion],
        output_file: Path,
        metadata: Dict[str, Any]
    ) -> None:
        """
        Сохраняет результаты в JSON файл.
        """
        try:
            # Конвертируем в dict для JSON
            data = {
                "generated_at": datetime.now().isoformat(),
                "metadata": metadata,
                "suggestions": [
                    {
                        "source_url": str(s.source_url),
                        "target_url": str(s.target_url),
                        "anchor_text": s.anchor_text,
                        "similarity_score": s.similarity_score,
                        "method_generated": s.method_generated
                    }
                    for s in suggestions
                ]
            }
            
            # Создаем директорию если нужно
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Записываем JSON
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info("results_saved", output_file=str(output_file))
            
        except Exception as e:
            logger.error(
                "failed_to_save_results",
                output_file=str(output_file),
                error=str(e)
            )
