# ReviewIntel – System Architecture

## 1. Architectural Overview

**ReviewIntel** is a two-stage Retrieval-Augmented Generation (RAG) system built exclusively with **free, locally runnable, and free-tier tools**. To ensure fast interactive responses in Streamlit and strict isolation between restaurants, the architecture is split into:

1. **Offline Ingestion Pipeline:** Loads `data/zomato.csv`, cleans and deduplicates restaurant records and `reviews_list` tuples, chunks review text with restaurant metadata, generates local embeddings, and persists vectors in **ChromaDB**.
2. **Online Retrieval & Generation Pipeline:** Validates user queries against safety guardrails, resolves the target restaurant, retrieves restaurant-filtered review chunks from **ChromaDB**, and generates evidence-based answers using the **Groq Free Tier** LLM.

### Design Principles
- **Single Source of Truth:** Only `data/zomato.csv` (`ManikaSaini/zomato-restaurant-recommendation`) is used—no web scraping, external APIs, or live Zomato calls.
- **Strict Restaurant Isolation:** Every vector query applies a hard metadata filter on the resolved restaurant so reviews from different restaurants are never mixed.
- **Zero-Hallucination Grounding:** Answers, aspect breakdowns, and improvement suggestions are generated solely from retrieved reviews and always paired with original review evidence cards.
- **100% Free Stack:** Local Python processing, local embeddings, local persistent ChromaDB, Streamlit UI, and Groq Free Tier inference.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph OFFLINE["Offline Ingestion Pipeline (Run Once / On Data Update)"]
        DS["Zomato Dataset<br/>data/zomato.csv<br/>51,717 rows x 17 cols"]
        PREP["Preprocessing &amp; Cleaning<br/>Pandas + ast.literal_eval<br/>Deduplicate &amp; Normalize"]
        CHUNK["Review Chunking<br/>Split Long Reviews<br/>Attach Restaurant Metadata"]
        EMB_OFF["Local Embedding Model<br/>sentence-transformers<br/>all-MiniLM-L6-v2"]
        CHROMA[("Persistent Vector DB<br/>ChromaDB<br/>./chroma_db")]
        REST_IDX[("Restaurant Lookup Index<br/>Unique Names &amp; Review Counts<br/>8,792 Restaurants")]

        DS --> PREP
        PREP --> CHUNK
        PREP --> REST_IDX
        CHUNK --> EMB_OFF
        EMB_OFF --> CHROMA
    end

    subgraph ONLINE["Online Retrieval &amp; Generation Pipeline (Interactive)"]
        USER["User / Restaurant Owner<br/>Streamlit Web UI"]
        GUARD_IN["Input Guardrails<br/>Off-Topic &amp; Prompt Injection<br/>Check"]
        MATCH["Restaurant Resolver<br/>Exact / Fuzzy Match against<br/>Restaurant Lookup Index"]
        EMPTY_CHK{"Restaurant Found<br/>&amp; Has Reviews?"}
        NO_REV["Fallback Response<br/>Not Found or<br/>No reviews available"]
        EMB_ON["Query Embedding<br/>Same Local Model<br/>all-MiniLM-L6-v2"]
        RETRIEVE["Metadata-Filtered Search<br/>ChromaDB Top-K Retrieval<br/>Filter: restaurant_name"]
        PROMPT["Grounded Prompt Builder<br/>System Rules + Query +<br/>Retrieved Review Chunks"]
        GROQ["Groq Free Tier LLM<br/>API Key via .env"]
        UI_OUT["Structured Response<br/>Summary + Pos/Neg + Improvements<br/>+ Original Review Evidence Cards"]

        USER --> GUARD_IN
        GUARD_IN --> MATCH
        MATCH --> REST_IDX
        MATCH --> EMPTY_CHK
        EMPTY_CHK -- "No" --> NO_REV
        NO_REV --> USER
        EMPTY_CHK -- "Yes" --> EMB_ON
        EMB_ON --> RETRIEVE
        CHROMA --> RETRIEVE
        RETRIEVE --> PROMPT
        PROMPT --> GROQ
        GROQ --> UI_OUT
        RETRIEVE --> UI_OUT
        UI_OUT --> USER
    end
```

---

## 3. Offline Ingestion Pipeline

The offline pipeline transforms the raw `574 MB` CSV (`51,717` rows, `17` columns) into a clean, deduplicated, semantically indexed knowledge base stored locally on disk.

```mermaid
flowchart LR
    A["Load CSV<br/>pandas.read_csv<br/>data/zomato.csv"] --> B["Normalize Fields<br/>Clean name, rate, location<br/>cuisines, approx_cost"]
    B --> C["Parse reviews_list<br/>ast.literal_eval<br/>Extract rating &amp; text tuples"]
    C --> D["Deduplicate per Restaurant<br/>Merge multi-row listings<br/>e.g. Mane Thindi across 3 rows"]
    D --> E["Privacy &amp; Text Cleaning<br/>Drop phone column<br/>Strip RATED prefix &amp; noise"]
    E --> F["Chunk Reviews<br/>Preserve short reviews<br/>Split long reviews with overlap"]
    F --> G["Generate Embeddings<br/>sentence-transformers<br/>Local CPU/GPU Batching"]
    G --> H[("Persist to ChromaDB<br/>Vectors + Text + Metadata")]
    D --> I[("Save Restaurant Index<br/>Name, Location, Cuisines<br/>Aggregate Rate, Review Count")]
```

### Offline Stage Details

1. **Dataset Loading (`Pandas`):**
   - Reads `data/zomato.csv` (`51,717` rows, `8,792` unique `name` values).
   - Identifies rows with empty `reviews_list` (`"[]"`, `7,595` rows) vs. populated `reviews_list` (`44,122` rows).

2. **Cleaning, Normalization & Deduplication:**
   - **Restaurant Name Normalization:** Trim whitespace and create a normalized lookup key (`restaurant_name_normalized`) while preserving the display `name`.
   - **Multi-Row Consolidation:** Because Zomato lists the same restaurant under multiple `listed_in(city)` or `listed_in(type)` entries (e.g., `Mane Thindi` appears in `3` rows), reviews for the same restaurant are aggregated and deduplicated so repeated listings do not skew retrieval.
   - **Rating Normalization:** Standardize `rate` variations (e.g., `"3.9/5"`, `"3.9 /5"`, `"NEW"`, `NaN`).
   - **Review Parsing:** Safely parse `reviews_list` stringified tuples `('Rated X.0', 'RATED\n  ...')` into structured records containing `review_rating` and cleaned `review_text`.
   - **Privacy Filtering:** Exclude the `phone` column from indexing and sanitize any personal contact patterns from review text.

3. **Review Chunking:**
   - Short and medium reviews are kept as single self-contained chunks so context is never fragmented.
   - Long reviews exceeding the chunk threshold (e.g., `~400–500` tokens) are split with a small overlap (`~50` tokens).
   - Every chunk stores rich metadata:
     - `restaurant_name` (display name)
     - `restaurant_name_normalized` (exact filter key)
     - `location` and `listed_in_city`
     - `cuisines` and `rest_type`
     - `aggregate_rate` and `approx_cost`
     - `review_rating` (per-review rating from `reviews_list`)
     - `review_index` and `chunk_index`

4. **Local Embedding Generation & Persistent Storage:**
   - Uses a free, locally runnable Hugging Face / `sentence-transformers` model (e.g., `all-MiniLM-L6-v2`).
   - Persists embeddings, chunk texts, and metadata into a local **ChromaDB** collection (`./chroma_db`).
   - Writes a lightweight restaurant metadata index (`restaurant_index.json` or `parquet`) so the online app can instantly list restaurants, resolve names, and detect zero-review restaurants (`7,595` raw rows / restaurants with `0` extracted reviews) without querying the vector store.

---

## 4. Online Retrieval & Generation Pipeline

The online pipeline handles real-time user queries from the Streamlit UI, enforcing guardrails before and after LLM generation.

```mermaid
sequenceDiagram
    participant U as "User (Streamlit UI)"
    participant G as "Guardrail Layer"
    participant R as "Restaurant Resolver"
    participant E as "Local Embedder"
    participant C as "ChromaDB"
    participant L as "Groq Free Tier LLM"

    U->>G: "Submit restaurant name &amp; question"
    G->>G: "Check prompt injection &amp; off-topic intent"
    alt "Off-topic or Injection Detected"
        G-->>U: "Politely decline &amp; restate scope"
    else "Valid Review Query"
        G->>R: "Resolve target restaurant"
        R->>R: "Match against Restaurant Index"
        alt "Restaurant Not Found"
            R-->>U: "No matching restaurant found in dataset"
        else "Restaurant Has 0 Reviews"
            R-->>U: "No reviews available for this restaurant."
        else "Restaurant Has Reviews"
            R->>E: "Embed user question"
            E-->>C: "Query vector + filter(restaurant_name_normalized)"
            C-->>L: "Return Top-K restaurant-specific review chunks"
            L->>L: "Generate grounded summary, aspects &amp; improvements"
            L-->>U: "Display AI Answer + Review Evidence Cards"
        end
    end
```

### Online Stage Details

1. **Input Guardrails:**
   - **Prompt Injection Defense:** Detects and blocks instructions attempting to override system rules, reveal system prompts, or bypass dataset restrictions.
   - **Topic Classification:** Ensures the query relates to restaurant reviews, food, service, ambience, pricing, or customer feedback; politely declines unrelated queries.

2. **Restaurant Resolution & No-Review Short-Circuit:**
   - Matches the user-selected or typed restaurant name against the prebuilt Restaurant Lookup Index (supporting exact match, case-insensitive match, and disambiguation by `location` if multiple branches exist).
   - If not found: informs the user clearly without calling the LLM.
   - If found with `0` usable reviews: immediately returns `"No reviews available for this restaurant."`

3. **Metadata-Filtered Semantic Retrieval:**
   - Encodes the user's natural-language question using the **same** local `sentence-transformers` model used during ingestion.
   - Queries ChromaDB with a strict metadata filter (`where={"restaurant_name_normalized": target_key}`) to retrieve the top-$K$ most relevant review chunks (e.g., $K = 8\text{--}12$).
   - Guarantees zero cross-restaurant review leakage.

4. **Evidence-Based Answer Generation (Groq Free Tier):**
   - Constructs a structured prompt containing:
     - System instructions enforcing dataset-only grounding, no fabrication, and PII protection.
     - Restaurant profile (`name`, `location`, `cuisines`, `aggregate_rate`).
     - Numbered retrieved review chunks with their individual `review_rating`.
     - The user's question.
   - Calls the **Groq Free Tier** API (credentials loaded from `.env`) to produce:
     - **AI Summary:** Direct answer to the user's question.
     - **Positive Feedback Points:** Strengths supported by retrieved reviews.
     - **Negative Feedback Points:** Complaints/issues supported by retrieved reviews.
     - **Improvement Suggestions:** Actionable recommendations strictly derived from the negative feedback patterns.

5. **Streamlit UI Rendering:**
   - Displays the Welcome section, 4 clickable Example Prompts, Restaurant Search/Selector, Chat Interface, Structured AI Response, Feedback Analysis, **Review Evidence Cards** (showing the exact original review text and rating from ChromaDB), and the required academic/Zomato disclaimer footer.

---

## 5. Free-Only Technology Stack

| Layer | Technology | Cost / License | Purpose |
| :--- | :--- | :--- | :--- |
| **Language & IDE** | Python 3.11+, VS Code | Free / Open Source | Core runtime and development environment |
| **Data Processing** | Pandas | Free / BSD | Loading `data/zomato.csv`, cleaning, deduplication |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free / Local | Local semantic vector generation (no API cost) |
| **Vector Store** | ChromaDB (Persistent Local) | Free / Apache 2.0 | Local vector + metadata storage and filtered retrieval |
| **RAG Orchestration** | LangChain or lightweight custom Python pipeline | Free / Open Source | Prompt formatting, retrieval chaining, guardrails |
| **LLM Inference** | Groq Free Tier API | Free Tier | Fast LLM answer generation (`GROQ_API_KEY` in `.env`) |
| **Frontend UI** | Streamlit | Free / Apache 2.0 | Interactive web app, evidence cards, chat UI |
| **Config & VCS** | `python-dotenv`, Git, GitHub | Free | Environment variable management and version control |
| **Hosting** | Free-tier cloud hosting (e.g., Streamlit Community Cloud) | Free Tier | Public deployment subject to free-tier memory limits |

---

## 6. Guardrails & Enforcement Mapping

| Guardrail Rule | Architectural Enforcement Point |
| :--- | :--- |
| **Dataset Restriction** | Offline ingestion loads only `data/zomato.csv`; no external tools/APIs exist in online pipeline. |
| **No Review Mixing** | Mandatory ChromaDB `where` metadata filter on `restaurant_name_normalized` for every query. |
| **No Hallucinations** | Low-temperature Groq prompt restricted to retrieved context + UI displays raw Review Evidence Cards. |
| **No-Review Handling** | Pre-retrieval check against Restaurant Lookup Index returns `"No reviews available for this restaurant."` |
| **Off-Topic & Prompt Injection** | Pre-retrieval input guardrail layer + hardened system prompt ignoring user rule overrides. |
| **Privacy / PII Protection** | `phone` excluded during offline ingestion; PII patterns redacted before storage and generation. |

---

## 7. Target Project Structure

```text
ReviewIntel/
├── data/
│   └── zomato.csv                  # Source Hugging Face dataset (read-only)
├── docs/
│   ├── problemStatement.md         # Complete project context & requirements
│   └── architecture.md             # System architecture (this document)
├── chroma_db/                      # Persistent local ChromaDB store (generated offline)
├── src/
│   ├── ingestion/
│   │   ├── preprocess.py           # CSV loading, cleaning, review parsing, deduplication
│   │   ├── chunker.py              # Review chunking & metadata attachment
│   │   └── build_index.py          # Local embedding generation & ChromaDB persistence
│   ├── rag/
│   │   ├── guardrails.py           # Off-topic, prompt injection & PII checks
│   │   ├── resolver.py             # Restaurant name matching & zero-review checks
│   │   ├── retriever.py            # Metadata-filtered ChromaDB retrieval
│   │   └── generator.py            # Groq Free Tier grounded answer generation
│   └── app.py                      # Streamlit frontend application
├── tests/
│   └── test_evaluation.py          # 20+ test queries covering retrieval, guardrails & edge cases
├── .env                            # Local GROQ_API_KEY (gitignored)
├── .gitignore
└── requirements.txt
```
