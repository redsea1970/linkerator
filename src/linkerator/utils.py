import hashlib
import re
from typing import List, Optional
from urllib.parse import urlparse


def normalize_url(url: str) -> str:
    """
    Нормализует URL (убирает фрагменты, приводит к нижнему регистру).
    """
    parsed = urlparse(url)
    # Убираем фрагмент и приводим к нижнему регистру
    normalized = f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path}"
    if parsed.query:
        normalized += f"?{parsed.query}"
    return normalized


def extract_keywords(text: str, max_keywords: int = 5) -> List[str]:
    """
    Простое извлечение ключевых слов из текста.
    """
    # Убираем пунктуацию
    text = re.sub(r'[^\w\s]', ' ', text)
    # Разбиваем на слова
    words = text.lower().split()
    
    # Убираем стоп-слова (очень простой список)
    stop_words = {'и', 'в', 'на', 'с', 'по', 'для', 'а', 'но', 'или', 'из', 'за', 'от'}
    words = [w for w in words if w not in stop_words and len(w) > 3]
    
    # Возвращаем уникальные слова (сохраняя порядок)
    seen = set()
    unique_words = []
    for w in words:
        if w not in seen:
            seen.add(w)
            unique_words.append(w)
    
    return unique_words[:max_keywords]


def get_url_hash(url: str) -> str:
    """
    Создает хеш URL для использования в качестве ID.
    """
    return hashlib.md5(url.encode()).hexdigest()[:8]
