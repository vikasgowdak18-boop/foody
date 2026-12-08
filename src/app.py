"""Phase 7: ReviewIntel Streamlit web application."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path when invoked via `streamlit run src/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.generator import GroqAnswerGenerator
from src.rag.pipeline import PipelineResponse, ReviewIntelPipeline
from src.rag.resolver import RestaurantResolver
from src.rag.retriever import RetrievedReview, ReviewRetriever

INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "restaurant_index.json"
CHROMA_DIR = PROJECT_ROOT / "data" / "Chroma"

EXAMPLE_PROMPTS: tuple[str, ...] = (
    "What are customers complaining about?",
    "What do customers like most?",
    "How is the food quality and taste?",
    "What improvements should this restaurant consider?",
)

REQUIRED_FOOTER = (
    "This application uses a publicly available Zomato restaurant dataset sourced from "
    "Hugging Face. ReviewIntel is an independent academic project and is not affiliated "
    "with or endorsed by Zomato."
)


@st.cache_resource(show_spinner="Loading ReviewIntel index and embedding model...")
def load_pipeline() -> ReviewIntelPipeline:
    """Load resolver, ChromaDB retriever, and Groq generator once per server process."""
    resolver = RestaurantResolver(INDEX_PATH)
    retriever = ReviewRetriever(CHROMA_DIR)
    generator = GroqAnswerGenerator()
    return ReviewIntelPipeline(resolver=resolver, retriever=retriever, generator=generator)


def render_evidence_cards(reviews: list[RetrievedReview]) -> None:
    """Render original customer reviews as expandable/styled evidence cards."""
    if not reviews:
        return
    st.markdown("#### Supporting Review Evidence Cards")
    for idx, rev in enumerate(reviews, 1):
        sim_text = f" | Similarity: {rev.similarity_score:.2f}" if rev.similarity_score is not None else ""
        header = f"Review {idx} — Rating: {rev.review_rating_str} | {rev.location}{sim_text}"
        with st.expander(header, expanded=(idx <= 2)):
            st.markdown(f"**Restaurant:** {html.escape(rev.restaurant_name)} ({html.escape(rev.location)})")
            st.markdown(f"**Cuisines:** {html.escape(rev.cuisines)} | **Aggregate Rating:** {html.escape(rev.aggregate_rate)}")
            st.write(rev.review_text)


def render_pipeline_response(resp: PipelineResponse) -> None:
    """Display the structured RAG answer, metadata, and evidence cards."""
    if resp.restaurant:
        r = resp.restaurant
        st.caption(
            f"**{r.get('name', '')}** · {r.get('location', 'Unknown')} · "
            f"{r.get('cuisines', 'Unknown')} · Aggregate Rating: {r.get('aggregate_rate', 'Unrated')} "
            f"· Dataset Reviews: {r.get('review_count', 0)}"
        )

    if resp.status == "OK":
        st.markdown(resp.answer)
        render_evidence_cards(resp.evidence_reviews)
    elif resp.status == "AMBIGUOUS":
        st.warning(resp.message)
        if resp.candidates:
            st.markdown("**Matching branches:**")
            for cand in resp.candidates[:10]:
                st.markdown(
                    f"- **{cand['name']}** — {cand['location']} "
                    f"(Rating: {cand['aggregate_rate']}, Reviews: {cand['review_count']})"
                )
    elif resp.status == "NO_REVIEWS":
        st.info("No reviews available.")
    elif resp.status in {"GUARDRAIL_BLOCKED", "NOT_FOUND", "NO_VECTOR_RESULTS"}:
        st.warning(resp.answer)
    elif resp.status == "LLM_ERROR":
        st.error(resp.message)
        render_evidence_cards(resp.evidence_reviews)


def main() -> None:
    st.set_page_config(
        page_title="ReviewIntel – Restaurant Review Intelligence",
        page_icon="🍽️",
        layout="wide",
    )

    # 1. Welcome Section
    st.title("ReviewIntel")
    st.subheader("AI-Powered Restaurant Review Intelligence System")
    st.markdown(
        "Ask natural-language questions about any restaurant in the Zomato dataset to uncover "
        "customer satisfaction patterns, recurring complaints, and evidence-backed improvement ideas."
    )

    # Load RAG pipeline safely
    try:
        pipeline = load_pipeline()
    except FileNotFoundError as exc:
        st.error(f"Startup configuration error: {exc}")
        st.markdown("---")
        st.caption(REQUIRED_FOOTER)
        return

    # Sidebar: Restaurant Search & Selector
    with st.sidebar:
        st.header("Restaurant Search")
        all_options = pipeline.resolver.list_restaurant_options()
        option_labels = ["Auto-detect from question / Custom search"] + [
            f"{r['name']} — {r['location']} ({r['aggregate_rate']}, {r['review_count']} revs)"
            for r in all_options
        ]
        selected_idx = st.selectbox(
            "Select a restaurant",
            options=range(len(option_labels)),
            format_func=lambda i: option_labels[i],
            index=0,
        )

        selected_record = all_options[selected_idx - 1] if selected_idx > 0 else None
        custom_name = ""
        if selected_record is None:
            custom_name = st.text_input(
                "Or type a restaurant name",
                placeholder="e.g., Mane Thindi",
            )

        active_key = (
            selected_record["restaurant_id"]
            if selected_record is not None
            else f"custom:{custom_name.strip().lower()}"
        )
        if st.session_state.get("active_restaurant_key") != active_key:
            st.session_state["active_restaurant_key"] = active_key
            st.session_state["chat_history"] = []

        if selected_record is not None:
            st.markdown("---")
            st.markdown(f"**Selected:** {selected_record['name']}")
            st.markdown(f"**Location:** {selected_record['location']}")
            st.markdown(f"**Cuisines:** {selected_record['cuisines']}")
            st.markdown(f"**Rating:** {selected_record['aggregate_rate']} ({selected_record['review_count']} reviews)")

    # 2. Four Example Prompts
    st.markdown("#### Try an Example Question")
    cols = st.columns(4)
    clicked_prompt: str | None = None
    for col, prompt_text in zip(cols, EXAMPLE_PROMPTS):
        if col.button(prompt_text, use_container_width=True):
            clicked_prompt = prompt_text

    # 3. Chat History
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for entry in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            render_pipeline_response(entry["response"])

    # 4. Chat Input
    user_input = st.chat_input("Ask a question about customer reviews (e.g., What are customers complaining about at Mane Thindi?)")
    query = clicked_prompt or user_input

    if query is not None:
        if not query.strip():
            st.warning("Please enter a question about restaurant reviews.")
        else:
            with st.chat_message("user"):
                st.write(query)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving reviews and generating evidence-based insights..."):
                    resp = pipeline.run(
                        question=query,
                        restaurant_name=custom_name if selected_record is None else selected_record["name"],
                        location=selected_record["location"] if selected_record is not None else None,
                        restaurant_id=selected_record["restaurant_id"] if selected_record is not None else None,
                        n_results=5,
                    )
                render_pipeline_response(resp)

            st.session_state["chat_history"].append({"question": query, "response": resp})

    # 5. Required Footer
    st.markdown("---")
    st.caption(REQUIRED_FOOTER)


if __name__ == "__main__":
    main()
