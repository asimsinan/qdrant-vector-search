"""
Qdrant İş Arama Modülü
Strategy Pattern kullanarak esnek arama yöntemleri sağlar
"""

import os

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText, Query, SearchRequest
from sentence_transformers import SentenceTransformer
import torch


class SearchStrategy(ABC):
    """Arama stratejileri için soyut temel sınıf"""
    
    def __init__(self, client: QdrantClient, model: SentenceTransformer, collection_name: str):
        self.client = client
        self.model = model
        self.collection_name = collection_name
    
    @abstractmethod
    def search(self, query_text: str, **kwargs) -> List[Any]:
        """Arama stratejisini çalıştır"""
        pass
    
    def _encode_query(self, query_text: str) -> List[float]:
        """Sorgu metnini EmbeddingGemma kullanarak vektöre dönüştür"""
        query_prompt = f"task: search result | query: {query_text}"
        query_vector = self.model.encode_query(query_prompt)
        return query_vector.tolist()


class SimpleSearchStrategy(SearchStrategy):
    """Basit semantik arama - filtre yok, sadece benzerlik"""
    
    def search(self, query_text: str, limit: int = 10, **kwargs) -> List[Any]:
        """Filtre olmadan basit semantik arama"""
        query_vector = self._encode_query(query_text)
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )
        
        return results


class FilteredSearchStrategy(SearchStrategy):
    """Metadata filtreleri ile filtrelenmiş semantik arama (ÖNERİLEN - VARSayILAN)"""
    
    def search(
        self,
        query_text: str,
        location: Optional[str] = None,
        company: Optional[str] = None,
        work_type: Optional[str] = None,
        employment_type: Optional[str] = None,
        date_posted: Optional[str] = None,
        limit: int = 10,
        score_threshold: float = 0.6,
        **kwargs
    ) -> List[Any]:
        """
        Metadata filtreleme ve kalite eşiği ile filtrelenmiş semantik arama
        
        Filtreler uygulandığında skorlar doğal olarak daha düşük olur.
        Bu yüzden eşik değeri dinamik olarak ayarlanır.
        """
        query_vector = self._encode_query(query_text)
        
        # Filtre koşullarını oluştur
        filter_conditions = []
        
        if location:
            filter_conditions.append(
                FieldCondition(key="location", match=MatchText(text=location))
            )
        
        if company:
            filter_conditions.append(
                FieldCondition(key="company", match=MatchText(text=company))
            )
        
        if work_type:
            filter_conditions.append(
                FieldCondition(key="work_type", match=MatchValue(value=work_type))
            )
        
        if employment_type:
            filter_conditions.append(
                FieldCondition(key="employment_type", match=MatchValue(value=employment_type))
            )
        
        if date_posted:
            filter_conditions.append(
                FieldCondition(key="date_posted", match=MatchValue(value=date_posted))
            )
        
        # Filtre objesi oluştur (koşul varsa)
        search_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        # Filtreler uygulandığında skorlar düşer, bu yüzden eşik değerini dinamik ayarla
        # Daha fazla filtre = daha esnek eşik değeri
        effective_threshold = score_threshold
        if search_filter and score_threshold > 0.45:
            # Filtre başına 0.15 azalt, maksimum 0.25 azaltma (ama 0.45'in altına düşme)
            num_filters = len(filter_conditions)
            threshold_reduction = min(0.25, num_filters * 0.15)
            effective_threshold = max(0.45, score_threshold - threshold_reduction)
        
        # Filtrelenmiş arama yap
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=search_filter,
            score_threshold=effective_threshold,
            limit=limit
        )
        
        return results


class BatchSearchStrategy(SearchStrategy):
    """Birden fazla sorgu için toplu arama"""
    
    def search(
        self,
        queries: List[str],
        limit_per_query: int = 5,
        **kwargs
    ) -> List[List[Any]]:
        """Birden fazla sorgu için toplu arama"""
        # Tüm sorguları vektöre dönüştür
        query_vectors = []
        for query_text in queries:
            query_vector = self._encode_query(query_text)
            query_vectors.append(query_vector)
        
        # Toplu arama - payload'ları açıkça iste
        results = self.client.search_batch(
            collection_name=self.collection_name,
            requests=[
                SearchRequest(
                    vector=vec,
                    limit=limit_per_query,
                    with_payload=True
                )
                for vec in query_vectors
            ]
        )
        
        return results


class HybridSearchStrategy(SearchStrategy):
    """Vektör benzerliği ve anahtar kelime eşleştirmeyi birleştiren hibrit arama"""
    
    def search(
        self,
        query_text: str,
        keyword_filter: Optional[str] = None,
        keyword_field: str = "title",
        limit: int = 10,
        score_threshold: float = 0.6,
        **kwargs
    ) -> List[Any]:
        """
        Hibrit arama: vektör benzerliği + anahtar kelime eşleştirme
        
        keyword_filter: Belirtilen alanda bulunması gereken anahtar kelime
        keyword_field: Anahtar kelimeyi aranacağı alan (varsayılan: "title")
        """
        query_vector = self._encode_query(query_text)
        
        # Anahtar kelime filtresi oluştur (varsa)
        search_filter = None
        if keyword_filter:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key=keyword_field,
                        match=MatchText(text=keyword_filter)
                    )
                ]
            )
        
        # Hibrit arama için query_points kullan
        search_query = Query(
            vector=query_vector,
            filter=search_filter,
            limit=limit
        )
        
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=search_query
        )
        
        return results.results


class ScoredSearchStrategy(SearchStrategy):
    """Minimum benzerlik skoru eşiği ile arama"""
    
    def search(
        self,
        query_text: str,
        score_threshold: float = 0.7,
        limit: int = 10,
        **kwargs
    ) -> List[Any]:
        """Minimum benzerlik skoru eşiği ile arama"""
        query_vector = self._encode_query(query_text)
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            score_threshold=score_threshold,
            limit=limit
        )
        
        return results


class AdvancedFilterSearchStrategy(SearchStrategy):
    """Karmaşık payload filtreleri ile gelişmiş arama"""
    
    def search(
        self,
        query_text: str,
        filters_dict: Dict[str, Any],
        limit: int = 10,
        score_threshold: float = 0.6,
        **kwargs
    ) -> List[Any]:
        """
        Karmaşık payload filtreleri ile gelişmiş arama
        
        filters_dict: Filtre koşulları içeren sözlük
            Örnek: {
                'location': 'New York',
                'work_type': 'Remote',
                'company': 'Google'
            }
        """
        query_vector = self._encode_query(query_text)
        
        # Filtre koşullarını oluştur
        filter_conditions = []
        
        for key, value in filters_dict.items():
            if value:
                # String alanlar için MatchText, tam eşleşme için MatchValue kullan
                if isinstance(value, str):
                    filter_conditions.append(
                        FieldCondition(key=key, match=MatchText(text=value))
                    )
                else:
                    filter_conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )
        
        search_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=search_filter,
            score_threshold=score_threshold,
            limit=limit
        )
        
        return results


class JobSearchManager:
    """Ana arama yöneticisi - Strategy Pattern kullanır"""
    
    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "Jobs",
        model_dir: str = "./models",
        default_strategy: str = "filtered"
    ):
        """
        İş Arama Yöneticisini başlat
        
        Args:
            qdrant_url: Qdrant sunucu URL'i
            collection_name: Collection adı
            model_dir: Embedding modelinin bulunduğu dizin
            default_strategy: Varsayılan arama stratejisi ('filtered', 'simple', 'batch', vb.)
        """
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        
        # Cihaz tespiti
        if torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'
        
        # Model yolunu belirle (sadece models/embeddinggemma-300m)
        model_path = os.path.join(model_dir, "embeddinggemma-300m")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model bulunamadı: {model_path}"
            )
        
        # Modeli yükle (sadece yerel dizinden, indirme yok)
        self.model = SentenceTransformer(
            model_path,
            device=device,
            local_files_only=True
        )
        
        # Mevcut stratejileri kaydet
        self.strategies = {
            'simple': SimpleSearchStrategy(self.client, self.model, collection_name),
            'filtered': FilteredSearchStrategy(self.client, self.model, collection_name),
            'batch': BatchSearchStrategy(self.client, self.model, collection_name),
            'hybrid': HybridSearchStrategy(self.client, self.model, collection_name),
            'scored': ScoredSearchStrategy(self.client, self.model, collection_name),
            'advanced': AdvancedFilterSearchStrategy(self.client, self.model, collection_name),
        }
        
        # Varsayılan stratejiyi ayarla (filtered önerilir)
        self.default_strategy_name = default_strategy
        self.current_strategy = self.strategies.get(default_strategy, self.strategies['filtered'])
    
    def set_strategy(self, strategy_name: str):
        """Çalışma zamanında arama stratejisini değiştir"""
        if strategy_name not in self.strategies:
            raise ValueError(
                f"Bilinmeyen strateji: {strategy_name}. "
                f"Mevcut: {list(self.strategies.keys())}"
            )
        self.current_strategy = self.strategies[strategy_name]
        self.default_strategy_name = strategy_name
    
    def search(self, *args, **kwargs):
        """
        Mevcut stratejiyi kullanarak arama yap
        
        Bu bir kolaylık metodudur, mevcut stratejiye yönlendirir.
        Stratejileri doğrudan da çağırabilirsiniz: manager.strategies['filtered'].search(...)
        """
        return self.current_strategy.search(*args, **kwargs)
    
    def get_strategy(self, strategy_name: str) -> SearchStrategy:
        """İsme göre belirli bir stratejiyi al"""
        return self.strategies.get(strategy_name)
    
    def display_results(self, results: List[Any], query: str = ""):
        """Arama sonuçlarını güzel bir şekilde yazdır"""
        if not results:
            print(f"Sorgu için sonuç bulunamadı: '{query}'")
            return
        
        print(f"\n{'='*80}")
        if query:
            print(f"Arama Sorgusu: '{query}'")
        print(f"{len(results)} sonuç bulundu")
        print(f"{'='*80}\n")
        
        for i, result in enumerate(results, 1):
            payload = result.payload if hasattr(result, 'payload') else result
            score = result.score if hasattr(result, 'score') else 'N/A'
            
            print(f"{i}. Benzerlik Skoru: {score:.4f}" if isinstance(score, (int, float)) else f"{i}. Skor: {score}")
            print(f"   Başlık: {payload.get('title', 'N/A')}")
            print(f"   Şirket: {payload.get('company', 'N/A')}")
            print(f"   Konum: {payload.get('location', 'N/A')}")
            print(f"   Tarih: {payload.get('date_posted', 'N/A')}")
            print(f"   Tür: {payload.get('employment_type', 'N/A')}")
            print(f"   Link: {payload.get('link', 'N/A')}")
            desc = payload.get('description', '')
            if desc:
                print(f"   Açıklama: {desc[:150]}...")
            print()


def create_search_manager(
    qdrant_url: str = "http://localhost:6333",
    collection_name: str = "Jobs",
    model_dir: str = "./models"
) -> JobSearchManager:
    """
    Varsayılan ayarlarla JobSearchManager oluşturmak için factory fonksiyonu
    
    Returns:
        'filtered' stratejisi varsayılan olan JobSearchManager örneği
    """
    return JobSearchManager(
        qdrant_url=qdrant_url,
        collection_name=collection_name,
        model_dir=model_dir,
        default_strategy="filtered"
    )
