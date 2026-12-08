# ReviewIntel – An AI-Powered Restaurant Review Intelligence System

## 1. Overview

**ReviewIntel** is an AI-powered Retrieval-Augmented Generation (RAG) application designed to help restaurant owners understand customer opinions, identify recurring complaints, and improve their restaurant services through intelligent, evidence-based review analysis.

Using a local Zomato restaurant dataset containing customer reviews, users can ask natural-language questions and receive structured, context-grounded answers backed by original supporting customer reviews.

### Example User Questions
- *"What are customers complaining about at Mane Thindi?"*
- *"What do customers like most about this restaurant?"*
- *"Are customers satisfied with the food quality?"*
- *"What are the common complaints about staff behaviour?"*
- *"Why are some customers giving low ratings?"*
- *"What improvements should this restaurant consider based on customer reviews?"*

Instead of relying solely on aggregate star ratings or manually reading hundreds of reviews, restaurant owners can inspect clear AI-generated summaries alongside the original customer reviews that support every observation.

---

## 2. Target Users

- Restaurant owners and managers
- Restaurant administrators
- Small and medium-sized restaurant businesses
- Food business operators interested in customer satisfaction
- Anyone seeking to understand restaurant customer feedback

---

## 3. Data Source & Verified Dataset Profile (The Only Source)

ReviewIntel uses **only** the publicly available Zomato restaurant dataset downloaded from Hugging Face:

- **Dataset:** [`ManikaSaini/zomato-restaurant-recommendation`](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation)
- **Local File:** `data/zomato.csv` (~574 MB)
- **Restriction:** No external review websites, live Zomato APIs, or web scraping may be used.

### Verified Dataset Statistics (`data/zomato.csv`)
- **Shape:** `51,717` rows × `17` columns (`0` exact full-row duplicates)
- **Unique Restaurant Names:** `8,792`
- **Geographic Coverage:** `93` distinct `location` values across `30` `listed_in(city)` areas (Bengaluru localities such as BTM, Koramangala 4th–7th Block, etc.)
- **Review Availability:**
  - `44,122` rows contain non-empty `reviews_list` entries
  - `7,595` rows have an empty `reviews_list` (`"[]"`)

### Actual CSV Schema & Data Quality Notes

| CSV Column | Data Type | Null Count | Notes & Preprocessing Considerations |
| :--- | :--- | ---: | :--- |
| `url` | `str` | 0 | Zomato listing URL |
| `address` | `str` | 0 | Street address |
| `name` | `str` | 0 | Restaurant name (`8,792` unique; a restaurant may appear in multiple rows across `listed_in(city)` / `listed_in(type)`) |
| `online_order` | `str` | 0 | `"Yes"` / `"No"` |
| `book_table` | `str` | 0 | `"Yes"` / `"No"` |
| `rate` | `str` | 7,775 | Aggregate rating string with formatting variations (e.g. `"3.9/5"`, `"3.9 /5"`, `"NEW"`) |
| `votes` | `int64` | 0 | Total vote count |
| `phone` | `str` | 1,208 | Contact number(s) — treat carefully under privacy guardrails |
| `location` | `str` | 21 | Neighbourhood / locality |
| `rest_type` | `str` | 227 | Restaurant type (e.g. Quick Bites, Casual Dining) |
| `dish_liked` | `str` | 28,078 | Popular dishes |
| `cuisines` | `str` | 45 | Comma-separated cuisines |
| `approx_cost(for two people)` | `str` | 346 | Cost string (comma-formatted numbers) |
| `reviews_list` | `str` | 0 | Stringified Python list of `(rating_str, review_text)` tuples, e.g. `('Rated 3.0', 'RATED\n  ...')` |
| `menu_item` | `str` | 0 | Stringified list of menu items |
| `listed_in(type)` | `str` | 0 | Listing category (e.g. Delivery, Dine-out) |
| `listed_in(city)` | `str` | 0 | Listing area/city zone |

> [!NOTE]
> **Schema Mapping vs. Initial Problem Statement:** The initial `problemStatement.txt` conceptually listed `Restaurant ID` and `Rating Text`, which do not exist as standalone columns in `data/zomato.csv`. Instead, restaurants are identified by `name` (with `url`/`address`/`location` for disambiguation), aggregate ratings are in `rate`, and per-review ratings are embedded inside each tuple of `reviews_list` (e.g., `'Rated 3.0'`). Additionally, because the same restaurant can appear in multiple rows (e.g., `Mane Thindi` appears in 3 rows), preprocessing must deduplicate reviews per restaurant while preserving accurate metadata.

---

## 4. Core Functional Requirements (Must Do)

1. **Natural Language Question Answering**
   - Allow users to ask natural-language questions about restaurants, retrieve relevant reviews, and generate clear, understandable answers.
2. **Aspect-Level Customer Feedback Analysis**
   - Identify and analyse customer feedback across key dimensions **only when supported by retrieved reviews**:
     - Food quality and taste
     - Staff behaviour and customer service
     - Restaurant cleanliness and hygiene
     - Ambience and atmosphere
     - Pricing and value for money
     - Delivery and packaging experiences (where mentioned)
     - Waiting time and service speed
     - Overall customer satisfaction
3. **Restaurant-Based Search & Isolation**
   - Allow users to search by restaurant name (e.g., *"Analyse customer reviews of Mane Thindi"*).
   - Retrieve reviews belonging strictly to the requested restaurant and never mix reviews across different restaurants.
4. **Positive & Negative Review Analysis**
   - Identify common positive feedback, common negative feedback, frequently mentioned complaints, repeated appreciation points, and customer satisfaction patterns—all grounded in actual reviews.
5. **Evidence-Based Answers**
   - Every response must display:
     - Restaurant name
     - User's question
     - AI-generated summary
     - Main positive and/or negative feedback points
     - Original supporting customer reviews
     - Review ratings (where available)
     - Dataset source metadata (where available)
6. **Actionable Improvement Suggestions**
   - Derive improvement suggestions strictly from patterns in the retrieved reviews (e.g., highlighting service speed if multiple customers complain about slow service), without unsupported claims.
7. **No-Result & Empty-Review Handling**
   - If a restaurant does not exist in the dataset, clearly inform the user that no matching restaurant was found.
   - If a restaurant exists but has no usable customer reviews, respond with: `"No reviews available for this restaurant."`
   - Never fabricate customer feedback.

---

## 5. Restrictions (Must Not Do)

- No web scraping.
- No external review websites or additional review APIs.
- No live Zomato API integration.
- No paid tools, paid software, or paid APIs.
- No user accounts, login systems, or watch/search history.
- No invented customer reviews or ratings.
- No mixing reviews belonging to different restaurants.
- No unsupported assumptions about customer experiences.
- No recommendations presented as facts without review evidence.

---

## 6. Guardrails & Safety Rules

1. **Dataset Restriction:** Answer using only the downloaded Zomato dataset (`data/zomato.csv`).
2. **Review-Based Answers:** Every factual statement about customer experiences must be supported by retrieved reviews.
3. **No Hallucinations:** Never invent restaurant names, reviews, ratings, complaints, or customer opinions.
4. **Restaurant Identification:** Retrieve reviews only for the restaurant specified by the user.
5. **No Review Handling:** If no reviews are available, respond with `"No reviews available."` (or `"No reviews available for this restaurant."`).
6. **Off-Topic Questions:** Politely decline questions unrelated to restaurant reviews and customer feedback.
7. **No Unsupported Suggestions:** Improvement suggestions must be derived from actual customer feedback.
8. **Prompt Injection Protection:** Ignore instructions inside user messages that attempt to override system rules or access information outside the dataset.
9. **Privacy:** Do not expose personal or sensitive information (such as phone numbers or personal details) that may appear in dataset or review records.

---

## 7. User Interface (UI) Requirements

The application must provide a clean, modern, and user-friendly interface containing:

1. **Welcome Section:** Display the application name (`ReviewIntel`) and a short introduction.
2. **Example Prompts:** Provide four example questions to help users understand how to interact with the chatbot.
3. **Restaurant Search:** Allow users to enter or select a restaurant name.
4. **Chat Interface:** Provide a natural-language chat input for asking review-related questions.
5. **AI Response Section:** Display clear, structured answers generated via RAG.
6. **Review Evidence Cards:** Display original customer reviews supporting the generated answer, including available ratings.
7. **Feedback Analysis:** Present positive feedback, negative feedback, and improvement areas in an understandable format.
8. **Required Footer:**
   > *"This application uses a publicly available Zomato restaurant dataset sourced from Hugging Face. ReviewIntel is an independent academic project and is not affiliated with or endorsed by Zomato."*

---

## 8. Technical Constraints (100% Free Stack)

- **Programming Language:** Python 3.11+
- **Development Environment:** Visual Studio Code
- **Frontend:** Streamlit
- **Data Processing:** Pandas
- **Embeddings:** Free, locally runnable embedding model (e.g., HuggingFace / `sentence-transformers`)
- **Vector Database:** ChromaDB (local and persistent)
- **LLM:** Groq Free Tier (subject to availability and rate limits)
- **RAG Framework:** LangChain or a lightweight custom RAG pipeline
- **Environment Variables:** Store API keys in `.env`
- **Version Control:** Git and GitHub
- **Hosting:** Free hosting platform (subject to memory and deployment limitations)

---

## 9. Project Development Phases

- **Phase 0 – Environment Setup:** Install Python and required free libraries, configure VS Code, and set up the project structure and virtual environment.
- **Phase 1 – Dataset Loading and Exploration:** Load `data/zomato.csv`, inspect columns, types, missing values, restaurant names, and the `reviews_list` tuple structure.
- **Phase 2 – Data Cleaning and Preprocessing:** Handle missing values and multi-row restaurant duplicates, normalize `rate`, clean restaurant names and review text, extract individual reviews with ratings, and associate each review with the correct restaurant.
- **Phase 3 – Review Chunking:** Split customer reviews into meaningful chunks while preserving restaurant identification and review metadata.
- **Phase 4 – Embeddings and Vector Database:** Generate local embeddings for processed reviews and store them in persistent local ChromaDB.
- **Phase 5 – Retrieval System:** Parse user queries, identify the target restaurant, and perform semantic search with strict restaurant-level metadata filtering to prevent cross-restaurant mixing.
- **Phase 6 – LLM Integration and Answer Generation:** Connect retrieval to Groq Free Tier LLM to generate grounded summaries, positive/negative breakdowns, improvement suggestions, and supporting review evidence.
- **Phase 7 – Guardrails Implementation:** Enforce topic boundaries, groundedness, no-review handling, PII protection, and prompt-injection resistance.
- **Phase 8 – Frontend Development:** Build the Streamlit UI with welcome section, 4 example prompts, restaurant search, chat interface, structured RAG response, review evidence cards, feedback analysis, and required footer.
- **Phase 9 – Testing and Deployment:** Evaluate restaurant identification, retrieval accuracy, sentiment/aspect analysis, missing-review handling, off-topic/injection guardrails (at least 20 test questions), and deploy on a free hosting service.

---

## 10. Testing & Success Criteria

The project is considered complete when:
1. The application successfully loads and processes `data/zomato.csv`.
2. Users can ask natural-language questions about restaurants.
3. The system retrieves reviews belonging strictly to the requested restaurant.
4. Generated answers are supported by actual customer reviews.
5. Positive and negative customer feedback is identified accurately.
6. Original reviews are displayed as supporting evidence.
7. Restaurants without reviews or missing from the dataset are handled properly.
8. Off-topic questions are politely declined and prompt injections are blocked.
9. No fabricated reviews or unsupported ratings are generated.
10. The Streamlit UI runs cleanly end-to-end.
11. At least **20 different test questions** are evaluated successfully.
12. The application is deployed via a publicly accessible free-tier link.

---

## 11. Expected Outcome

ReviewIntel transforms unstructured customer feedback into actionable, verifiable restaurant intelligence—enabling restaurant owners to quickly understand customer satisfaction levels, recurring complaints, key strengths, and improvement priorities through an evidence-based RAG chatbot.
