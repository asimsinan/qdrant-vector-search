# Qdrant Job Search System

A complete vector search system for job postings using **EmbeddingGemma-300m** embeddings and **Qdrant** vector database. This project allows you to embed job data and perform semantic search with multiple search strategies.

## 🚀 Features

- **Semantic Job Search**: Find jobs by meaning, not just keywords
- **Multiple Search Strategies**: 6 different search methods for different use cases
- **Batch Processing**: Efficient embedding and upserting of large datasets
- **Flexible Filtering**: Filter by location, company, work type, and more
- **Production Ready**: Optimized with HNSW indexing and batch operations

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Search Strategies](#search-strategies)
- [Examples](#examples)
- [Configuration](#configuration)

## 🏃 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Start Qdrant with Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 3. Download EmbeddingGemma-300m Model

Clone the model from Hugging Face (requires Git LFS):

```bash
# Install Git LFS if not already installed
git lfs install

# Clone the model
git clone https://huggingface.co/google/embeddinggemma-300m models/embeddinggemma-300m

# Download the actual model files (not just pointers)
cd models/embeddinggemma-300m
git lfs pull
cd ../..
```

**Alternative**: Download via Python:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/embeddinggemma-300m",
    local_dir="models/embeddinggemma-300m"
)
```

### 4. Embed Jobs (First Time)

```bash
python embed_and_upsert_jobs.py
```

This will:
- Read your `jobs.csv` file
- Embed all job descriptions
- Upsert to Qdrant collection "Jobs"

**Note**: Model must be in `models/embeddinggemma-300m/` directory.

### 4. Search Jobs

```python
from search_jobs import create_search_manager

# Create search manager
manager = create_search_manager()

# Search for jobs
results = manager.search(
    query_text="data scientist machine learning",
    location="New York",
    limit=5
)

# Display results
manager.display_results(results)
```

**Configuration** (in script):
- `CSV_FILE`: Path to your jobs CSV file
- `COLLECTION_NAME`: Qdrant collection name (default: "Jobs")
- `EMBED_BATCH_SIZE`: Batch size for embedding (default: 64)
- `UPSERT_BATCH_SIZE`: Batch size for upserting (default: 500)

## 🔍 Search Strategies

The system uses **Strategy Pattern** to provide 6 different search methods. Each strategy is optimized for different use cases.

### 💡 Quick Answer: Filtered Search with Just query_text

**What happens if you use Filtered Search with only `query_text`?**

```python
# This works perfectly!
results = manager.search(
    query_text="data scientist"
    # No filters provided
)
```

**Result**:
- ✅ Performs semantic search (finds jobs by meaning)
- ✅ Applies quality threshold (default: `score_threshold=0.6`)
- ✅ No metadata filters applied (searches all locations, companies)
- ✅ Returns top results based on similarity score

**Difference from Simple Search**:
- **Filtered Search** (no filters): Has `score_threshold=0.6` by default (quality control)
- **Simple Search**: No score threshold (returns all results, even low similarity)

### 🔍 Location in Query Text vs. Location Parameter

**What happens if your query contains location but you don't use the `location` parameter?**

```python
# Query contains "new york" but no location parameter
results = manager.search(
    query_text="data scientist with machine learning experience in new york"
    # No location="New York" parameter
)
```

**What Happens**:
1. ✅ **Semantic Understanding**: Query is embedded as a whole, "new york" is part of the semantic meaning
2. ✅ **Jobs May Match**: Results may include jobs in New York because embedding understands location context
3. ⚠️ **Not a Strict Filter**: Not a guaranteed filter - results are ranked by overall similarity, not location match
4. ⚠️ **May Return Other Locations**: Could also return:
   - Jobs mentioning "New York" in description but located elsewhere
   - Similar jobs in other cities (San Francisco, Boston, etc.)
   - Jobs with high semantic similarity but different locations

**Recommendation**:
- **For precise location filtering**: Use the `location` parameter
- **For flexible location matching**: Include location in query text (but expect less precision)
- **Best practice**: Combine both for semantic search + strict filtering

### 1. Filtered Search (Recommended) ⭐

**Best for**: Most job search scenarios

Combines semantic similarity with metadata filtering and quality thresholds.

**Features**:
- ✅ Semantic matching (finds jobs by meaning)
- ✅ Metadata filtering (location, company, work type)
- ✅ Quality control (minimum similarity score)
- ✅ Fast and optimized

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Search with filters
results = manager.search(
    query_text="remote software engineer with Python experience",
    location="Remote",
    company="Google",
    work_type="Full-time",
    limit=10,
    score_threshold=0.6  # Only results with >60% similarity
)

manager.display_results(results)
```

**When to Use**:
- Most common job searches
- When you need location/company filters
- When you want quality control (score threshold)
- Production applications

---

### 2. Simple Search

**Best for**: Quick searches without filters

Basic semantic search without any metadata filtering.

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Switch to simple search
manager.set_strategy('simple')

# Simple search
results = manager.search(
    query_text="machine learning engineer",
    limit=5
)

manager.display_results(results)
```

**When to Use**:
- Quick testing
- When you don't need filters
- Simple similarity matching
- Prototyping

---

### 3. Batch Search

**Best for**: Searching multiple queries at once

Search with multiple queries simultaneously for efficiency.

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Switch to batch search
manager.set_strategy('batch')

# Search multiple queries at once
queries = [
    "data scientist in San Francisco",
    "software engineer remote",
    "product manager startup"
]

batch_results = manager.search(
    queries=queries,
    limit_per_query=3
)

# Display results for each query
for i, query_results in enumerate(batch_results):
    print(f"\n{'='*60}")
    print(f"Query: {queries[i]}")
    print(f"{'='*60}")
    for result in query_results:
        payload = result.payload if hasattr(result, 'payload') and result.payload else {}
        title = payload.get('title', 'N/A') if payload else 'N/A'
        print(f"  - {title} (Score: {result.score:.4f})")
```

**When to Use**:
- Multiple search queries at once
- Batch processing
- Comparing different queries
- Performance optimization

---

### 4. Hybrid Search

**Best for**: Combining semantic search with exact keyword matching

Searches by semantic similarity AND requires specific keywords to appear.

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Switch to hybrid search
manager.set_strategy('hybrid')

# Search with keyword requirement
results = manager.search(
    query_text="Python developer",
    keyword_filter="remote",  # Must contain "remote"
    keyword_field="title",     # In the title field
    limit=10,
    score_threshold=0.6
)

manager.display_results(results)
```

**When to Use**:
- Need exact keyword matches + semantic search
- Require specific terms to appear
- Combining keyword and semantic requirements
- Precise filtering

---

### 5. Scored Search

**Best for**: High-quality results only

Search with a minimum similarity threshold to filter out low-relevance results.

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Switch to scored search
manager.set_strategy('scored')

# Only get highly relevant results
results = manager.search(
    query_text="machine learning engineer with deep learning experience",
    score_threshold=0.8,  # Only results with >80% similarity
    limit=10
)

manager.display_results(results)
```

**When to Use**:
- Need only highly relevant results
- Quality over quantity
- Top candidates only
- High precision requirements

---

### 6. Advanced Filter Search

**Best for**: Complex filtering with multiple conditions

Advanced search with dictionary-based filters for complex queries.

**Example**:

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Switch to advanced search
manager.set_strategy('advanced')

# Complex filtering
results = manager.search(
    query_text="data analyst",
    filters_dict={
        'location': 'New York, NY',
        'work_type': 'Remote',
        'employment_type': 'Full-time',
        'date_posted': '2025-04-14'  # Specific date
    },
    limit=10,
    score_threshold=0.6
)

manager.display_results(results)
```

**When to Use**:
- Complex filtering requirements
- Multiple filter conditions
- Dynamic filter building
- Advanced use cases

---

## 💡 Complete Examples

### Example 1: Job Search with Filters

```python
from search_jobs import create_search_manager

# Create manager (default: filtered search)
manager = create_search_manager()

# Search for remote Python jobs
results = manager.search(
    query_text="Python developer remote work",
    location="Remote",
    limit=5,
    score_threshold=0.7
)

# Display results
manager.display_results(results, "Python developer remote work")
```

### Example 2: Multiple Strategies

```python
from search_jobs import create_search_manager

manager = create_search_manager()

# Try different strategies
strategies = ['filtered', 'simple', 'scored']

for strategy in strategies:
    manager.set_strategy(strategy)
    print(f"\n=== {strategy.upper()} Strategy ===")
    
    results = manager.search(
        "data scientist",
        limit=3
    )
    
    for result in results:
        payload = result.payload if hasattr(result, 'payload') and result.payload else {}
        title = payload.get('title', 'N/A') if payload else 'N/A'
        print(f"  - {title} ({result.score:.4f})")
```

### Example 3: Run Sample Search Script

Run the sample search script:

```bash
python sample_search.py
```

## ⚙️ Configuration

### Model Configuration

In `embed_and_upsert_jobs.py`:

```python
MODEL_DIR = "./models"  # Model storage directory
EMBEDDING_DIM = 768     # EmbeddingGemma dimension
```

### Qdrant Configuration

```python
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Jobs"
```

### Batch Sizes

```python
EMBED_BATCH_SIZE = 64    # Larger = faster but more memory
UPSERT_BATCH_SIZE = 500  # Larger = faster uploads
```

### Indexing Optimization

```python
OPTIMIZE_BULK_UPLOAD = True  # Disable indexing during upload for speed
```

## 📊 Performance Tips

1. **Batch Sizes**: Increase `EMBED_BATCH_SIZE` if you have more GPU memory
2. **Score Threshold**: Use 0.6-0.7 for balanced results, 0.8+ for high quality only
3. **Limit**: Use appropriate limits (10-20 for most cases)
4. **Indexing**: Let HNSW indexing complete for optimal search speed

## 🎯 Choosing the Right Strategy

| Strategy | When to Use | Speed | Flexibility |
|----------|-------------|-------|-------------|
| **Filtered** | Most cases | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ |
| **Simple** | Quick tests | ⚡⚡⚡⚡ | ⭐⭐ |
| **Batch** | Multiple queries | ⚡⚡⚡⚡ | ⭐⭐⭐ |
| **Hybrid** | Keyword + semantic | ⚡⚡ | ⭐⭐⭐⭐ |
| **Scored** | High quality only | ⚡⚡⚡ | ⭐⭐⭐ |
| **Advanced** | Complex filters | ⚡⚡ | ⭐⭐⭐⭐⭐ |


## 🔬 How Qdrant Filters Work (Technical)

**Question: Are filters appended to the embedding vector?**

**Answer: No!** Filters work through **pre-filtering** - they filter metadata BEFORE vector search.

### How It Works

1. **Pre-Filter**: Qdrant filters the collection by metadata first
   - Example: Only keeps points where `location="New York"`
   - Reduces search space (e.g., 69K → 5K points)

2. **Vector Search**: Then performs similarity search on filtered subset only
   - Calculates cosine similarity with query vector
   - Only searches the filtered points (much faster!)

3. **Results**: Returns top results ranked by similarity

### Visual Example

```
Collection: 69,751 jobs
    ↓
Filter: location="New York" (pre-filter)
    ↓
Filtered Subset: ~5,000 jobs in New York
    ↓
HNSW Index: Navigate graph structure (fast approximate search)
    ↓
Similarity Calculation: Cosine similarity for candidates
    ↓
Results: Top 10 by similarity score
```

**Key Points**:
- ✅ Filters are applied to **metadata** (payload), not vectors
- ✅ **Pre-filtering** happens before vector search (more efficient)
- ✅ **HNSW index** is used for fast approximate nearest neighbor search
- ✅ Embedding vectors are **never modified**
- ✅ Filters make searches **faster** by reducing search space
- ✅ HNSW makes vector search **much faster** than brute force (O(log n) vs O(n))

