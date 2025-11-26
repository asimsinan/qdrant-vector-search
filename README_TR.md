# Qdrant İş Arama Sistemi

**EmbeddingGemma-300m** embedding'leri ve **Qdrant** vektör veritabanı kullanarak iş ilanları için tam bir vektör arama sistemi. Bu proje ile iş verilerini embedding'e dönüştürebilir ve birden fazla arama stratejisi ile semantik arama yapabilirsiniz.

## 🚀 Özellikler

- **Semantik İş Arama**: İşleri anahtar kelime yerine anlama göre bulun
- **Çoklu Arama Stratejileri**: Farklı kullanım senaryoları için 6 farklı arama yöntemi
- **Toplu İşleme**: Büyük veri setleri için verimli embedding ve upsert işlemleri
- **Esnek Filtreleme**: Konum, şirket, çalışma türü ve daha fazlasına göre filtreleme
- **Üretim Hazır**: HNSW indeksleme ve batch işlemleri ile optimize edilmiş

## 📋 İçindekiler

- [Hızlı Başlangıç](#hızlı-başlangıç)
- [Kurulum](#kurulum)
- [İş Embedding'i](#iş-embeddingi)
- [Arama Stratejileri](#arama-stratejileri)
- [Örnekler](#örnekler)
- [Yapılandırma](#yapılandırma)

## 🏃 Hızlı Başlangıç

### 1. Bağımlılıkları Yükleyin

```bash
pip install -r requirements.txt
```

### 2. Ortamı Ayarlayın

Qdrant'ı Docker ile başlatın:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 3. İşleri Embedding'e Dönüştür (İlk Kez)

```bash
python embed_and_upsert_jobs.py
```

Bu işlem:
- `jobs.csv` dosyanızı okur
- Tüm iş açıklamalarını embedding'e dönüştürür
- Qdrant collection "Jobs"a yükler

**Not**: Model `models/embeddinggemma-300m/` dizininde olmalıdır.

### 4. İşleri Ara

```python
from search_jobs import create_search_manager

# Arama yöneticisini oluştur
manager = create_search_manager()

# İşleri ara
results = manager.search(
    query_text="data scientist machine learning",
    location="New York",
    limit=5
)

# Sonuçları göster
manager.display_results(results)
```

**Yapılandırma** (script içinde):
- `CSV_FILE`: İş CSV dosyanızın yolu
- `COLLECTION_NAME`: Qdrant collection adı (varsayılan: "Jobs")
- `EMBED_BATCH_SIZE`: Embedding için batch boyutu (varsayılan: 64)
- `UPSERT_BATCH_SIZE`: Upsert için batch boyutu (varsayılan: 500)

## 🔍 Arama Stratejileri

Sistem **Strategy Pattern** kullanarak 6 farklı arama yöntemi sağlar. Her strateji farklı kullanım senaryoları için optimize edilmiştir.

### 💡 Hızlı Cevap: Sadece query_text ile Filtrelenmiş Arama

**Filtrelenmiş Aramayı sadece `query_text` ile kullanırsanız ne olur?**

```python
# Bu mükemmel çalışır!
results = manager.search(
    query_text="data scientist"
    # Filtre verilmedi
)
```

**Sonuç**:
- ✅ Semantik arama yapar (işleri anlama göre bulur)
- ✅ Kalite eşiği uygular (varsayılan: `score_threshold=0.6`)
- ✅ Metadata filtresi uygulanmaz (tüm konumlar, şirketler aranır)
- ✅ Benzerlik skoruna göre en iyi sonuçları döndürür

**Basit Aramadan Farkı**:
- **Filtrelenmiş Arama** (filtre yok): Varsayılan olarak `score_threshold=0.6` vardır (kalite kontrolü)
- **Basit Arama**: Skor eşiği yok (düşük benzerlikli sonuçlar dahil tüm sonuçları döndürür)

### 🔍 Sorgu Metnindeki Konum vs. Konum Parametresi

**Sorgunuz konum içeriyor ama `location` parametresini kullanmıyorsanız ne olur?**

```python
# Sorgu "new york" içeriyor ama location parametresi yok
results = manager.search(
    query_text="new york'ta machine learning deneyimi olan data scientist"
    # location="New York" parametresi yok
)
```

**Ne Olur**:
1. ✅ **Semantik Anlama**: Sorgu bir bütün olarak embedding'e dönüştürülür, "new york" semantik anlamın bir parçasıdır
2. ✅ **İşler Eşleşebilir**: Sonuçlar New York'taki işleri içerebilir çünkü embedding konum bağlamını anlar
3. ⚠️ **Kesin Filtre Değil**: Garantili bir filtre değil - sonuçlar genel benzerliğe göre sıralanır, konum eşleşmesine göre değil
4. ⚠️ **Diğer Konumları Döndürebilir**: Ayrıca şunları döndürebilir:
   - Açıklamada "New York" geçen ama başka yerde olan işler
   - Diğer şehirlerde benzer roller (San Francisco, Boston, vb.)
   - Yüksek semantik benzerliği olan ama farklı konumlardaki işler

**Öneri**:
- **Kesin konum filtreleme için**: `location` parametresini kullanın
- **Esnek konum eşleştirme için**: Konumu sorgu metnine dahil edin (ama daha az hassasiyet bekleyin)
- **En iyi uygulama**: Semantik arama + kesin filtreleme için ikisini birleştirin

### 1. Filtrelenmiş Arama (Önerilen) ⭐

**En iyi kullanım**: Çoğu iş arama senaryosu

Semantik benzerliği metadata filtreleme ve kalite eşikleri ile birleştirir.

**Özellikler**:
- ✅ Semantik eşleştirme (işleri anlama göre bulur)
- ✅ Metadata filtreleme (konum, şirket, çalışma türü)
- ✅ Kalite kontrolü (minimum benzerlik skoru)
- ✅ Hızlı ve optimize

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Filtrelerle arama
results = manager.search(
    query_text="Python deneyimi olan remote software engineer",
    location="Remote",
    company="Google",
    work_type="Full-time",
    limit=10,
    score_threshold=0.6  # Sadece %60'tan fazla benzerlikli sonuçlar
)

manager.display_results(results)
```

**Ne Zaman Kullanılır**:
- En yaygın iş aramaları
- Konum/şirket filtrelerine ihtiyaç duyduğunuzda
- Kalite kontrolü istediğinizde (skor eşiği)
- Üretim uygulamaları

---

### 2. Basit Arama

**En iyi kullanım**: Filtre olmadan hızlı aramalar

Herhangi bir metadata filtreleme olmadan temel semantik arama.

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Basit aramaya geç
manager.set_strategy('simple')

# Basit arama
results = manager.search(
    query_text="machine learning engineer",
    limit=5
)

manager.display_results(results)
```

**Ne Zaman Kullanılır**:
- Hızlı testler
- Filtrelere ihtiyaç olmadığında
- Basit benzerlik eşleştirme
- Prototipleme

---

### 3. Toplu Arama

**En iyi kullanım**: Birden fazla sorguyu aynı anda aramak

Verimlilik için birden fazla sorguyu aynı anda arar.

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Toplu aramaya geç
manager.set_strategy('batch')

# Birden fazla sorguyu aynı anda ara
queries = [
    "data scientist in San Francisco",
    "software engineer remote",
    "product manager startup"
]

batch_results = manager.search(
    queries=queries,
    limit_per_query=3
)

# Her sorgu için sonuçları göster
for i, query_results in enumerate(batch_results):
    print(f"\n{'='*60}")
    print(f"Sorgu: {queries[i]}")
    print(f"{'='*60}")
    for result in query_results:
        payload = result.payload if hasattr(result, 'payload') and result.payload else {}
        title = payload.get('title', 'N/A') if payload else 'N/A'
        print(f"  - {title} (Skor: {result.score:.4f})")
```

**Ne Zaman Kullanılır**:
- Birden fazla arama sorgusu aynı anda
- Toplu işleme
- Farklı sorguları karşılaştırma
- Performans optimizasyonu

---

### 4. Hibrit Arama

**En iyi kullanım**: Semantik aramayı kesin anahtar kelime eşleştirmesi ile birleştirmek

Semantik benzerlik ile arar VE belirli anahtar kelimelerin görünmesini gerektirir.

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Hibrit aramaya geç
manager.set_strategy('hybrid')

# Anahtar kelime gereksinimi ile arama
results = manager.search(
    query_text="Python developer",
    keyword_filter="remote",  # "remote" içermeli
    keyword_field="title",     # Başlık alanında
    limit=10,
    score_threshold=0.6
)

manager.display_results(results)
```

**Ne Zaman Kullanılır**:
- Kesin anahtar kelime eşleşmeleri + semantik arama gerektiğinde
- Belirli terimlerin görünmesini gerektirdiğinizde
- Anahtar kelime ve semantik gereksinimleri birleştirme
- Kesin filtreleme

---

### 5. Skorlu Arama

**En iyi kullanım**: Sadece yüksek kaliteli sonuçlar

Düşük ilgili sonuçları filtrelemek için minimum benzerlik eşiği ile arama.

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Skorlu aramaya geç
manager.set_strategy('scored')

# Sadece yüksek ilgili sonuçları al
results = manager.search(
    query_text="deep learning deneyimi olan machine learning engineer",
    score_threshold=0.8,  # Sadece %80'den fazla benzerlikli sonuçlar
    limit=10
)

manager.display_results(results)
```

**Ne Zaman Kullanılır**:
- Sadece yüksek ilgili sonuçlara ihtiyaç duyduğunuzda
- Kalite miktardan önce
- Sadece en iyi adaylar
- Yüksek hassasiyet gereksinimleri

---

### 6. Gelişmiş Filtre Arama

**En iyi kullanım**: Çoklu koşullarla karmaşık filtreleme

Karmaşık sorgular için sözlük tabanlı filtrelerle gelişmiş arama.

**Örnek**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Gelişmiş aramaya geç
manager.set_strategy('advanced')

# Karmaşık filtreleme
results = manager.search(
    query_text="data analyst",
    filters_dict={
        'location': 'New York, NY',
        'work_type': 'Remote',
        'employment_type': 'Full-time',
        'date_posted': '2025-04-14'  # Belirli tarih
    },
    limit=10,
    score_threshold=0.6
)

manager.display_results(results)
```

**Ne Zaman Kullanılır**:
- Karmaşık filtreleme gereksinimleri
- Çoklu filtre koşulları
- Dinamik filtre oluşturma
- Gelişmiş kullanım senaryoları

---

## 💡 Tam Örnekler

### Örnek 1: Filtrelerle İş Arama

```python
from search_jobs import create_search_manager

# Yönetici oluştur (varsayılan: filtrelenmiş arama)
manager = create_search_manager()

# Remote Python işlerini ara
results = manager.search(
    query_text="Python developer remote work",
    location="Remote",
    limit=5,
    score_threshold=0.7
)

# Sonuçları göster
manager.display_results(results, "Python developer remote work")
```

### Örnek 2: Çoklu Strateji

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Farklı stratejileri dene
strategies = ['filtered', 'simple', 'scored']

for strategy in strategies:
    manager.set_strategy(strategy)
    print(f"\n=== {strategy.upper()} Stratejisi ===")
    
    results = manager.search(
        "data scientist",
        limit=3
    )
    
    for result in results:
        payload = result.payload if hasattr(result, 'payload') and result.payload else {}
        title = payload.get('title', 'N/A') if payload else 'N/A'
        print(f"  - {title} ({result.score:.4f})")
```

### Örnek 3: Örnek Arama Script'i

`sample_search.py` dosyasını çalıştırın:

```bash
python sample_search.py
```

## ⚙️ Yapılandırma

### Model Yapılandırması

`embed_and_upsert_jobs.py` içinde:

```python
MODEL_DIR = "./models"  # Model depolama dizini
EMBEDDING_DIM = 768     # EmbeddingGemma boyutu
```

### Qdrant Yapılandırması

```python
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Jobs"
```

### Batch Boyutları

```python
EMBED_BATCH_SIZE = 64    # Daha büyük = daha hızlı ama daha fazla bellek
UPSERT_BATCH_SIZE = 500  # Daha büyük = daha hızlı yükleme
```

### İndeksleme Optimizasyonu

```python
OPTIMIZE_BULK_UPLOAD = True  # Yükleme sırasında hız için indekslemeyi devre dışı bırak
```

## 📊 Performans İpuçları

1. **Batch Boyutları**: Daha fazla GPU belleğiniz varsa `EMBED_BATCH_SIZE`'ı artırın
2. **Skor Eşiği**: Dengeli sonuçlar için 0.6-0.7, sadece yüksek kalite için 0.8+ kullanın
3. **Limit**: Uygun limitler kullanın (çoğu durum için 10-20)
4. **İndeksleme**: Optimal arama hızı için HNSW indekslemenin tamamlanmasını bekleyin

## 🎯 Doğru Stratejiyi Seçme

| Strateji | Ne Zaman Kullanılır | Hız | Esneklik |
|----------|---------------------|-----|----------|
| **Filtered** | Çoğu durum | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ |
| **Simple** | Hızlı testler | ⚡⚡⚡⚡ | ⭐⭐ |
| **Batch** | Çoklu sorgular | ⚡⚡⚡⚡ | ⭐⭐⭐ |
| **Hybrid** | Anahtar kelime + semantik | ⚡⚡ | ⭐⭐⭐⭐ |
| **Scored** | Sadece yüksek kalite | ⚡⚡⚡ | ⭐⭐⭐ |
| **Advanced** | Karmaşık filtreler | ⚡⚡ | ⭐⭐⭐⭐⭐ |


## 🔬 Qdrant Filtrelerinin Nasıl Çalıştığı (Teknik)

**Soru: Filtreler embedding vektörüne eklenir mi?**

**Cevap: Hayır!** Filtreler **ön-filtreleme** yoluyla çalışır - vektör aramasından ÖNCE metadata'yı filtreler.

### Nasıl Çalışır

1. **Ön-Filtre**: Qdrant önce metadata'ya göre collection'ı filtreler
   - Örnek: Sadece `location="New York"` olan noktaları tutar
   - Arama alanını azaltır (örn. 69K → 5K nokta)

2. **Vektör Arama**: Sonra sadece filtrelenmiş alt kümede benzerlik araması yapar
   - Sorgu vektörü ile kosinüs benzerliğini hesaplar
   - Sadece filtrelenmiş noktaları arar (çok daha hızlı!)

3. **Sonuçlar**: Benzerliğe göre en iyi sonuçları döndürür

### Görsel Örnek

```
Collection: 69,751 iş
    ↓
Filtre: location="New York" (ön-filtre)
    ↓
Filtrelenmiş Alt Küme: New York'ta ~5,000 iş
    ↓
HNSW İndeksi: Graf yapısında gezinme (hızlı yaklaşık arama)
    ↓
Benzerlik Hesaplama: Adaylar için kosinüs benzerliği
    ↓
Sonuçlar: Benzerlik skoruna göre ilk 10
```

**Önemli Noktalar**:
- ✅ Filtreler **metadata**'ya (payload) uygulanır, vektörlere değil
- ✅ **Ön-filtreleme** vektör aramasından önce gerçekleşir (daha verimli)
- ✅ **HNSW indeksi** hızlı yaklaşık en yakın komşu araması için kullanılır
- ✅ Embedding vektörleri **asla değiştirilmez**
- ✅ Filtreler arama alanını azaltarak aramaları **daha hızlı** yapar
- ✅ HNSW vektör aramasını brute force'tan **çok daha hızlı** yapar (O(log n) vs O(n))