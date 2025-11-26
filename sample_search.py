"""
JobSearchManager kullanımına basit örnekler
"""

from search_jobs import create_search_manager


def main():
    # Arama yöneticisini oluştur (varsayılan: filtered search - EN İYİ YÖNTEM)
    print("İş Arama Yöneticisi başlatılıyor...")
    manager = create_search_manager()
    
    # Örnek 1: Varsayılan filtrelenmiş arama (ÖNERİLEN)
    print("\n" + "="*80)
    print("Örnek 1: Varsayılan Filtrelenmiş Arama (EN İYİ YÖNTEM)")
    print("="*80)
    results = manager.search(
        query_text="machine learning deneyimi olan data scientist",
        location="New York",
        limit=5,
        score_threshold=0.6
    )
    manager.display_results(results, "New York'ta data scientist")
    
    # Örnek 2: Konum filtresi ile arama
    print("\n" + "="*80)
    print("Örnek 2: Konum Filtresi ile Arama")
    print("="*80)
    results = manager.search(
        query_text="remote software engineer",
        location="Remote",
        limit=5
    )
    manager.display_results(results, "remote software engineer")
    
    # Örnek 3: Basit arama (filtre yok)
    print("\n" + "="*80)
    print("Örnek 3: Basit Arama (Filtre Yok)")
    print("="*80)
    manager.set_strategy('simple')
    results = manager.search("Python developer", limit=3)
    manager.display_results(results, "Python developer")
    
    # Örnek 4: Toplu arama (birden fazla sorgu)
    print("\n" + "="*80)
    print("Örnek 4: Toplu Arama (Birden Fazla Sorgu)")
    print("="*80)
    manager.set_strategy('batch')
    queries = [
        "data scientist",
        "software engineer",
        "product manager"
    ]
    batch_results = manager.search(queries, limit_per_query=2)
    for i, query_results in enumerate(batch_results):
        print(f"\nSorgu: '{queries[i]}'")
        for result in query_results:
            # Payload None kontrolü
            payload = result.payload if hasattr(result, 'payload') and result.payload else {}
            title = payload.get('title', 'N/A') if payload else 'N/A'
            score = result.score if hasattr(result, 'score') else 'N/A'
            print(f"  - {title} (Skor: {score:.4f})")
    
    # Örnek 5: Yüksek kaliteli arama (yüksek eşik değeri)
    # Not: Eşik değeri 0.62+ sadece en ilgili sonuçları döndürür
    # (bu veri seti için skorlar genellikle 0.45-0.65 arasında)
    print("\n" + "="*80)
    print("Örnek 5: Yüksek Kaliteli Arama (Yüksek Eşik Değeri)")
    print("="*80)
    manager.set_strategy('scored')
    results = manager.search(
        "machine learning engineer",
        score_threshold=0.62,  # Sadece çok ilgili sonuçlar (en iyi eşleşmeler)
        limit=5
    )
    manager.display_results(results, "machine learning engineer (yüksek kalite)")


if __name__ == "__main__":
    main()
