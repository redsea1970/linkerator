import re
from typing import Tuple, List, Optional
import openai
import asyncio
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from .models import PageData
from .interfaces import BaseAnchorGenerator
from .config import settings
from .logger import get_logger


logger = get_logger(__name__)


class SmartAnchorGenerator(BaseAnchorGenerator):
    """
    Умный генератор анкоров с использованием rule-based подхода
    для высокого сходства и LLM для среднего сходства.
    """
    
    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key or (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key else None
        )
        self.openai_model = settings.openai_model
        
        # Инициализируем OpenAI клиент если есть ключ
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        
        logger.info(
            "initializing_anchor_generator",
            openai_available=self.openai_api_key is not None
        )
    
    async def generate_anchor(
        self,
        source_page: PageData,
        target_page: PageData,
        similarity_score: float
    ) -> Tuple[str, str]:
        """
        Генерирует анкор для ссылки.
        
        Args:
            source_page: Страница-источник
            target_page: Страница-цель
            similarity_score: Семантическое сходство
            
        Returns:
            Tuple[str, str]: (anchor_text, method_used)
        """
        logger.debug(
            "generating_anchor",
            source_url=str(source_page.url),
            target_url=str(target_page.url),
            similarity=similarity_score
        )
        
        # Rule-based для высокого сходства
        if similarity_score > 0.8:
            anchor, method = await self._generate_rule_based(source_page, target_page)
            if anchor:
                return anchor, method
        
        # LLM для среднего сходства или если rule-based не сработал
        if similarity_score <= 0.8 and self.openai_api_key:
            try:
                anchor = await self._generate_with_llm(source_page, target_page)
                if anchor:
                    return anchor, "llm"
            except Exception as e:
                logger.warning(
                    "llm_generation_failed",
                    error=str(e),
                    fallback=True
                )
        
        # Fallback
        return self._generate_fallback(target_page), "fallback"
    
    async def _generate_rule_based(
        self,
        source_page: PageData,
        target_page: PageData
    ) -> Tuple[Optional[str], str]:
        """
        Генерация на основе правил для высокого сходства.
        Извлекает ключевую фразу из H1 или первого предложения.
        """
        # Пробуем извлечь из H1
        if target_page.h1:
            # Берем первые 3-5 слов из H1
            words = target_page.h1.split()[:5]
            if len(words) >= 3:
                return ' '.join(words), "rule-based-h1"
        
        # Пробуем извлечь из первого предложения контента
        if target_page.content:
            # Ищем первое предложение
            sentences = re.split(r'[.!?]+', target_page.content)
            if sentences and sentences[0].strip():
                first_sentence = sentences[0].strip()
                words = first_sentence.split()[:5]
                if len(words) >= 3:
                    return ' '.join(words), "rule-based-content"
        
        return None, "rule-based-failed"
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((
            openai.error.RateLimitError,
            openai.error.APIConnectionError
        ))
    )
    async def _generate_with_llm(
        self,
        source_page: PageData,
        target_page: PageData
    ) -> Optional[str]:
        """
        Генерация анкоров через OpenAI API.
        """
        if not self.openai_api_key:
            return None
        
        # Подготавливаем контекст
        source_context = source_page.content[:200]  # Первые 200 символов
        h1_target = target_page.h1 or target_page.content[:100]
        
        prompt = (
            f"Сгенерируй 3 варианта анкор-текста для ссылки на страницу "
            f"с заголовком '{h1_target}', основываясь на контексте источника: "
            f"'{source_context}'. Анкоры должны быть короткими (2-5 слов), "
            f"естественными и разными по формулировке. "
            f"Верни только варианты, разделенные символом |"
        )
        
        try:
            # Запускаем в thread pool для неблокирующего вызова
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: openai.ChatCompletion.create(
                    model=self.openai_model,
                    messages=[
                        {"role": "system", "content": "Ты SEO-специалист, генерируешь релевантные анкоры."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=60,
                    n=1
                )
            )
            
            # Парсим ответ
            content = response.choices[0].message.content.strip()
            anchors = [a.strip() for a in content.split('|') if a.strip()]
            
            if anchors:
                # Выбираем случайный анкор из предложенных
                import random
                return random.choice(anchors)
            
        except Exception as e:
            logger.error("llm_api_error", error=str(e), exc_info=True)
            raise
        
        return None
    
    def _generate_fallback(self, target_page: PageData) -> str:
        """
        Fallback генерация, когда все остальное не сработало.
        """
        if target_page.h1:
            return f"Читать далее про {target_page.h1[:50]}..."
        elif target_page.content:
            # Берем первые 3 слова из контента
            words = target_page.content.split()[:3]
            return f"Подробнее о {' '.join(words)}..."
        else:
            return "Читать далее"
