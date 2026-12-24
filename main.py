#!/usr/bin/env python3
"""
Пример использования AI-агента Linkerator для семантической перелинковки.
"""
import asyncio
import sys
from pathlib import Path
from src.linkerator.pipeline import LinkeratorAgent


async def main():
    """Запускает Linkerator для указанного сайта."""
    # URL для анализа
    start_url = "https://example.com/blog/"
    
    # Проверяем аргументы командной строки
    if len(sys.argv) > 1:
        start_url = sys.argv[1]
    
    print(f"🚀 Запуск Linkerator для сайта: {start_url}")
    print("=" * 60)
    
    # Создаем агента (конфигурация подтягивается из .env)
    agent = LinkeratorAgent()
    
    # Запускаем пайплайн
    results = await agent.run(
        start_url=start_url,
        output_file=Path("./output/linkerator_results.json")
    )
    
    # Выводим результаты
    print(f"\n📊 Результаты:")
    print(f"   Сгенерировано {len(results)} связей")
    
    # Группируем по методам
    methods = {}
    for r in results:
        methods[r.method_generated] = methods.get(r.method_generated, 0) + 1
    
    print(f"   Методы генерации:")
    for method, count in methods.items():
        print(f"     - {method}: {count} ({count/len(results)*100:.1f}%)")
    
    # Показываем топ-5 самых сильных связей
    if results:
        print(f"\n🔗 Топ-5 самых сильных связей:")
        sorted_results = sorted(results, key=lambda x: x.similarity_score, reverse=True)[:5]
        for i, r in enumerate(sorted_results, 1):
            print(f"   {i}. {r.source_url} -> {r.target_url}")
            print(f"      Сходство: {r.similarity_score:.3f}")
            print(f"      Анкор: {r.anchor_text}")
            print(f"      Метод: {r.method_generated}")
            print()
    
    print(f"✅ Результаты сохранены в output/linkerator_results.json")


if __name__ == "__main__":
    asyncio.run(main())
