import os
import pandas as pd
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, HnswConfigDiff, OptimizersConfigDiff
from tqdm import tqdm
import numpy as np


# Yapılandırma
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Jobs"
CSV_FILE = "jobs.csv"
EMBEDDING_DIM = 768
MODEL_DIR = "./models"
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 500
OPTIMIZE_BULK_UPLOAD = True

# Qdrant bağlantısı
client = QdrantClient(url=QDRANT_URL)

# Model yükleme
model_path_to_use = os.path.join(MODEL_DIR, "embeddinggemma-300m")

if not os.path.exists(model_path_to_use):
    raise FileNotFoundError(f"Model dizini bulunamadı: {model_path_to_use}")

# Cihaz tespiti ve model yükleme
import torch
if torch.cuda.is_available():
    device = 'cuda'
    print("NVIDIA GPU kullanılıyor")
else:
    device = 'cpu'
    print("CPU kullanılıyor")

model = SentenceTransformer(
    model_path_to_use,
    device=device,
    local_files_only=True
)

# Collection oluştur veya kontrol et
try:
    collection_info = client.get_collection(COLLECTION_NAME)
except Exception:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        ),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100)
    )

# Toplu yükleme için indekslemeyi geçici olarak devre dışı bırak
if OPTIMIZE_BULK_UPLOAD:
    try:
        client.update_collection(
            collection_name=COLLECTION_NAME,
            hnsw_config=HnswConfigDiff(m=0)
        )
    except Exception as e:
        print(f"Hata: {e}")

# CSV dosyasını oku
df = pd.read_csv(CSV_FILE)

# Dokümanları hazırla
documents = []
metadata_list = []
point_ids = []

# CSV'deki her satırı işle ve embedding için hazırla
for idx, row in tqdm(df.iterrows(), total=len(df)):
    try:
        # CSV'den temel alanları oku (NaN değerleri boş string'e çevir)
        title = str(row.get('title', '')) if pd.notna(row.get('title')) else ''
        company = str(row.get('company', '')) if pd.notna(row.get('company')) else ''
        description = str(row.get('description', '')) if pd.notna(row.get('description')) else ''
        
        # Embedding için doküman metni oluştur
        # EmbeddingGemma formatı: "title: {başlık} | text: {içerik}"
        full_title = f"{title} - {company}".strip() if company else title
        text_content = f"{title}. {company}. {description}".strip()
        document_text = f"title: {full_title} | text: {text_content}"
        documents.append(document_text)
        
        # Qdrant'a kaydedilecek metadata'yı hazırla (filtreleme ve arama için)
        metadata = {
            "title": title,
            "company": company,
            "location": str(row.get('location', '')) if pd.notna(row.get('location')) else '',
            "link": str(row.get('link', '')) if pd.notna(row.get('link')) else '',
            "source": str(row.get('source', '')) if pd.notna(row.get('source')) else '',
            "date_posted": str(row.get('date_posted', '')) if pd.notna(row.get('date_posted')) else '',
            "work_type": str(row.get('work_type', '')) if pd.notna(row.get('work_type')) else '',
            "employment_type": str(row.get('employment_type', '')) if pd.notna(row.get('employment_type')) else '',
            "description": description[:1000]  # Açıklamayı 1000 karakter ile sınırla
        }
        metadata_list.append(metadata)
        
        # Qdrant'ta her nokta için benzersiz ID oluştur
        # CSV'de id varsa onu kullan, yoksa satır numarası + 1 kullan
        point_id = int(row.get('id', idx + 1)) if pd.notna(row.get('id')) else int(idx + 1)
        point_ids.append(point_id)
    except Exception as e:
        print(f"\nSatır {idx} hazırlanırken hata: {e}")
        continue

# Embedding ve upsert işlemi
total_upserted = 0
errors = 0

def is_valid_embedding(embedding):
    """Embedding vektörünün geçerli olup olmadığını kontrol et"""
    if isinstance(embedding, np.ndarray):
        return not (np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)))
    return all(np.isfinite(x) for x in embedding)

def convert_to_vector(embedding_row):
    """Embedding'i Python float listesine dönüştür"""
    if isinstance(embedding_row, np.ndarray):
        return embedding_row.astype(np.float64).tolist()
    return [float(x) for x in embedding_row]

# Dokümanları batch'ler halinde işle (bellek kullanımını optimize etmek için)
# Her batch: embed → kontrol et → Qdrant'a yükle
for i in tqdm(range(0, len(documents), EMBED_BATCH_SIZE), desc="Embedding & Upsert"):
    # Mevcut batch'i al
    batch_docs = documents[i:i + EMBED_BATCH_SIZE]
    batch_metadata = metadata_list[i:i + EMBED_BATCH_SIZE]
    batch_ids = point_ids[i:i + EMBED_BATCH_SIZE]
    
    # Boş veya geçersiz dokümanları filtrele (sadece geçerli string'leri kullan)
    valid_data = [
        (idx, doc, meta, pid) 
        for idx, (doc, meta, pid) in enumerate(zip(batch_docs, batch_metadata, batch_ids))
        if doc and isinstance(doc, str) and len(doc.strip()) > 0
    ]
    
    if not valid_data:
        continue  # Bu batch'te geçerli doküman yok, bir sonrakine geç
    
    # Geçerli verileri ayrı listelere ayır
    valid_indices, valid_docs, valid_metadata, valid_ids = zip(*valid_data)
    
    try:
        # Model kullanarak embedding vektörlerini oluştur
        # encode_document: EmbeddingGemma'nın özel metodu (title ve text'i birlikte işler)
        embeddings = model.encode_document(
            list(valid_docs),
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=len(valid_docs),
            normalize_embeddings=False
        )
        
        # NumPy array'i sürekli (contiguous) hale getir (performans için)
        if isinstance(embeddings, np.ndarray):
            embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        
        # Embedding'lerde NaN (Not a Number) veya inf (sonsuz) değerleri kontrol et
        # Bu değerler model hatası veya MPS sorunları nedeniyle oluşabilir
        valid_mask = np.array([is_valid_embedding(emb) for emb in embeddings])
        if not np.any(valid_mask):
            print(f"\nBatch {i}: Tüm embedding'lerde NaN bulundu, atlanıyor")
            errors += 1
            continue
        
        # Sadece geçerli embedding'leri kullan (NaN olanları çıkar)
        embeddings = embeddings[valid_mask]
        valid_indices = [valid_indices[j] for j in range(len(valid_mask)) if valid_mask[j]]
        valid_metadata = [valid_metadata[j] for j in range(len(valid_mask)) if valid_mask[j]]
        valid_ids = [valid_ids[j] for j in range(len(valid_mask)) if valid_mask[j]]
        
        # Qdrant'a yüklenecek PointStruct nesnelerini oluştur
        batch_points = []
        for j, embedding_row in enumerate(embeddings):
            try:
                # Bir kez daha kontrol et (güvenlik için)
                if not is_valid_embedding(embedding_row):
                    continue
                
                # NumPy array'i Python float listesine dönüştür (Qdrant bu formatı bekler)
                embedding_vector = convert_to_vector(embedding_row)
                
                # Embedding boyutunu kontrol et (768 olmalı)
                if len(embedding_vector) != EMBEDDING_DIM:
                    continue
                
                # Son güvenlik kontrolü: hala geçersiz değer varsa sıfırla
                # (Bu durumda embedding bozuk olabilir ama hata vermez)
                embedding_vector = [0.0 if not np.isfinite(x) else float(x) for x in embedding_vector]
                
                # Qdrant PointStruct oluştur: ID, vektör ve metadata içerir
                point = PointStruct(
                    id=valid_ids[j],
                    vector=embedding_vector,
                    payload=valid_metadata[j]  # Metadata: filtreleme ve arama için kullanılır
                )
                batch_points.append(point)
            except Exception as e:
                errors += 1
                continue
        
        # Hazırlanan point'leri Qdrant'a yükle
        # Büyük batch'leri daha küçük parçalara böl (Qdrant'ın batch limit'i için)
        if batch_points:
            for upsert_start in range(0, len(batch_points), UPSERT_BATCH_SIZE):
                upsert_batch = batch_points[upsert_start:upsert_start + UPSERT_BATCH_SIZE]
                try:
                    # Qdrant'a upsert yap (insert veya update)
                    client.upsert(
                        collection_name=COLLECTION_NAME,
                        points=upsert_batch
                    )
                    total_upserted += len(upsert_batch)
                except Exception as e:
                    print(f"\n❌ Upsert hatası (batch {i}, offset {upsert_start}): {e}")
                    errors += 1
    except Exception as e:
        # Embedding oluşturma hatası (model hatası, bellek hatası vb.)
        print(f"\n❌ Embedding hatası (batch {i}): {e}")
        errors += 1
        continue

# İndekslemeyi yeniden etkinleştir
if OPTIMIZE_BULK_UPLOAD:
    print("\n📊 HNSW indeksleme yeniden etkinleştiriliyor...")
    try:
        client.update_collection(
            collection_name=COLLECTION_NAME,
            hnsw_config=HnswConfigDiff(m=16)
        )
        client.update_collection(
            collection_name=COLLECTION_NAME,
            optimizer_config=OptimizersConfigDiff(indexing_threshold=100)
        )
    except Exception as e:
        print(f"İndeksleme hatası: {e}")
