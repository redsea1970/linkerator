import asyncio
import aiohttp
from bs4 import BeautifulSoup
from typing import List, Set, Optional
from urllib.parse import urljoin, urlparse
from asyncio import Semaphore
import chardet

from .models import PageData
from .config import settings
from .logger import get_logger
from .interfaces import BaseVectorizer


logger = get_logger(__name__)


class AsyncSiteCrawler:
    """
    Асинхронный краулер с соблюдением politeness policy.
    """
    
    def __init__(
        self,
        delay: float = settings.crawl_delay,
        max_pages: int = settings.max_pages,
        timeout: int = settings.request_timeout,
        user_agent: str = settings.user_agent
    ):
        self.delay = delay
        self.max_pages = max_pages
        self.timeout = timeout
        self.user_agent = user_agent
        self.visited_urls: Set[str] = set()
        self.pages: List[PageData] = []
        self.semaphore = Semaphore(10)  # Максимум 10 одновременных запросов
        
    async def crawl(self, start_url: str) -> List[PageData]:
        """
        Начинает краулинг с указанного URL.
        
        Args:
            start_url: Начальный URL для краулинга
            
        Returns:
            List[PageData]: Список обработанных страниц
        """
        logger.info("starting_crawl", start_url=start_url, max_pages=self.max_pages)
        
        # Очередь для BFS обхода
        queue = asyncio.Queue()
        await queue.put(start_url)
        
        # Получаем домен для ограничения краулинга
        start_domain = urlparse(start_url).netloc
        
        # Таймаут для контроля скорости запросов
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        connector = aiohttp.TCPConnector(limit=100)
        
        async with aiohttp.ClientSession(
            timeout=timeout,
            connector=connector,
            headers={"User-Agent": self.user_agent}
        ) as session:
            
            tasks = []
            for _ in range(min(10, self.max_pages)):  # Запускаем несколько воркеров
                task = asyncio.create_task(
                    self._worker(session, queue, start_domain)
                )
                tasks.append(task)
            
            # Ждем завершения всех задач
            await asyncio.gather(*tasks)
            
        logger.info(
            "crawl_completed",
            pages_crawled=len(self.pages),
            unique_urls=len(self.visited_urls)
        )
        return self.pages
    
    async def _worker(
        self,
        session: aiohttp.ClientSession,
        queue: asyncio.Queue,
        start_domain: str
    ) -> None:
        """Воркер для обработки URL из очереди."""
        while len(self.pages) < self.max_pages:
            try:
                # Получаем URL с таймаутом
                url = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                # Очередь пуста
                break
            
            if url in self.visited_urls or len(self.pages) >= self.max_pages:
                queue.task_done()
                continue
            
            # Проверяем домен
            if urlparse(url).netloc != start_domain:
                queue.task_done()
                continue
            
            self.visited_urls.add(url)
            
            try:
                async with self.semaphore:
                    page_data = await self._fetch_and_parse(session, url)
                    
                if page_data:
                    self.pages.append(page_data)
                    logger.debug(
                        "page_processed",
                        url=url,
                        total=len(self.pages)
                    )
                    
                    # Находим новые ссылки
                    if len(self.pages) < self.max_pages:
                        new_urls = await self._extract_links(session, url)
                        for new_url in new_urls:
                            if new_url not in self.visited_urls:
                                await queue.put(new_url)
                
                # Политическая задержка
                await asyncio.sleep(self.delay)
                
            except Exception as e:
                logger.error(
                    "error_processing_url",
                    url=url,
                    error=str(e),
                    exc_info=True
                )
            finally:
                queue.task_done()
    
    async def _fetch_and_parse(
        self,
        session: aiohttp.ClientSession,
        url: str
    ) -> Optional[PageData]:
        """Загружает и парсит страницу."""
        try:
            async with session.get(url, allow_redirects=True) as response:
                if response.status != 200:
                    logger.warning("bad_status", url=url, status=response.status)
                    return None
                
                # Определяем кодировку
                content = await response.read()
                encoding = chardet.detect(content)['encoding'] or 'utf-8'
                html = content.decode(encoding, errors='ignore')
                
                # Парсим HTML
                soup = BeautifulSoup(html, 'html.parser')
                
                # Удаляем скрипты и стили
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Получаем H1
                h1_tag = soup.find('h1')
                h1 = h1_tag.get_text(strip=True) if h1_tag else None
                
                # Получаем контент из параграфов (первые 1000 символов)
                paragraphs = soup.find_all('p')
                content_text = ' '.join(
                    p.get_text(strip=True) for p in paragraphs[:5]
                )[:5000]  # Ограничиваем длину
                
                if not content_text:
                    # Fallback на весь текст
                    content_text = soup.get_text(strip=True)[:5000]
                
                return PageData(
                    url=url,
                    h1=h1,
                    content=content_text
                )
                
        except aiohttp.ClientError as e:
            logger.warning("http_error", url=url, error=str(e))
            return None
        except Exception as e:
            logger.error("parse_error", url=url, error=str(e), exc_info=True)
            return None
    
    async def _extract_links(
        self,
        session: aiohttp.ClientSession,
        url: str
    ) -> Set[str]:
        """Извлекает все ссылки со страницы."""
        try:
            async with session.get(url) as response:
                if response.status != 200:
                    return set()
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                links = set()
                for a_tag in soup.find_all('a', href=True):
                    href = a_tag['href'].strip()
                    full_url = urljoin(url, href)
                    
                    # Проверяем, что ссылка валидна и это HTTP/HTTPS
                    parsed = urlparse(full_url)
                    if parsed.scheme in ('http', 'https') and parsed.netloc:
                        links.add(full_url)
                
                return links
                
        except Exception as e:
            logger.debug("link_extraction_error", url=url, error=str(e))
            return set()
