"""Agricultural Advisory section calling POST /api/v1/advisory."""

from __future__ import annotations

import html

import streamlit as st

from frontend.api_client import request_advisory

SAMPLE_QUESTIONS = [
    "What are the symptoms and management practices of cotton whitefly?",
    "How can farmers monitor cotton whitefly populations in the field?",
    "What biological control agents and natural enemies help suppress whitefly?",
    "What cultural practices reduce whitefly outbreaks in cotton?",
]


def render_advisory_view(backend_url: str, llm_configured: bool | None) -> None:
    """Render question form, optional detection context toggle, and grounded citations."""
    st.header("AI Agricultural Advisory")
    st.caption(
        "Ask cotton whitefly management questions grounded in retrieved agricultural PDFs."
    )

    if llm_configured is False:
        st.warning(
            "Backend reports that `GEMINI_API_KEY` is not configured. "
            "Live AI answer generation is temporarily unavailable until a valid Gemini API key is added to `.env`."
        )

    if "advisory_question_input" not in st.session_state:
        st.session_state["advisory_question_input"] = ""

    st.markdown("**Sample Questions:**")
    q_cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        with q_cols[idx % 2]:
            if st.button(sample, key=f"sample_q_{idx}", width="stretch"):
                st.session_state["advisory_question_input"] = sample

    question = st.text_area(
        "Your agricultural question",
        key="advisory_question_input",
        height=100,
        placeholder="e.g., What are the symptoms and IPM practices for cotton whitefly in Multan?",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        location = st.text_input(
            "Target farming region",
            value="Multan, Punjab, Pakistan",
            max_chars=120,
        )
    with c2:
        top_k = st.slider(
            "Retrieved document chunks (top_k)",
            min_value=1,
            max_value=15,
            value=5,
        )

    latest_det = st.session_state.get("latest_detection")
    include_detection = False
    if latest_det is not None:
        include_detection = st.checkbox(
            f"Include latest image detection context "
            f"(detected={latest_det['whitefly_detected']}, count={latest_det['whitefly_count']}, "
            f"max_conf={latest_det.get('max_confidence')})",
            value=True,
        )
    else:
        st.caption(
            "Tip: Run an image in **Whitefly Image Detection** first if you want to attach visual detection evidence."
        )

    if st.button("Get Grounded Advisory", type="primary", width="stretch"):
        cleaned_q = question.strip()
        if len(cleaned_q) < 3:
            st.error("Please enter a question with at least 3 characters.")
            return

        det_payload = latest_det if (include_detection and latest_det is not None) else None
        with st.spinner("Retrieving ChromaDB evidence and generating Gemini advisory..."):
            res = request_advisory(
                base_url=backend_url,
                question=cleaned_q,
                top_k=top_k,
                location=location.strip() or "Multan, Punjab, Pakistan",
                detection_context=det_payload,
            )

        if not res.ok or not res.data:
            if res.is_llm_unavailable:
                st.warning(
                    "Live AI generation is temporarily unavailable because LLM "
                    "generation could not be completed (missing key, quota limit, or upstream error). "
                    "No fabricated answer will be shown."
                )
                st.caption(f"Backend detail ({f'HTTP {res.status_code}' if res.status_code else 'Error'}): {res.error_message}")
            else:
                st.error(
                    f"Advisory request failed ({f'HTTP {res.status_code}' if res.status_code else 'Connection Error'}): "
                    f"{res.error_message}"
                )
            return

        st.session_state["last_advisory_response"] = res.data

    adv = st.session_state.get("last_advisory_response")
    if not adv:
        return

    st.subheader("Advisory Response")
    safe_answer = html.escape(adv["answer"]).replace("\n", "<br/>")
    st.markdown(f'<div class="answer-box">{safe_answer}</div>', unsafe_allow_html=True)

    meta1, meta2, meta3 = st.columns(3)
    meta1.metric("Model Used", str(adv.get("model_used", "unknown")))
    meta2.metric("Retrieval Time", f"{adv.get('retrieval_time_ms', 0.0):.1f} ms")
    meta3.metric("Generation Time", f"{adv.get('generation_time_ms', 0.0):.1f} ms")

    for warn in adv.get("warnings", []):
        st.warning(warn)

    verified = adv.get("cited_sources_verified", [])
    if verified:
        st.success("Verified citations referenced in answer: " + " | ".join(verified))

    citations = adv.get("citations", [])
    if citations:
        st.subheader(f"Retrieved Source Documents ({len(citations)})")
        for cit in citations:
            fname = html.escape(str(cit["filename"]))
            excerpt = html.escape(str(cit["excerpt"]))
            st.markdown(
                f"""
                <div class="citation-card">
                    <strong>Source {cit['source_index']}:</strong> <code>{fname}</code>
                    &mdash; <strong>Page {cit['page']}</strong>
                    <span style="float:right;font-size:0.85rem;color:#2E7D32;">
                        Similarity: {cit['similarity']:.4f} | Cosine Distance: {cit['distance']:.4f}
                    </span>
                    <p style="margin:0.45rem 0 0 0;font-size:0.88rem;color:#2B452E;">
                        {excerpt}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.info(adv.get("disclaimer", ""))
