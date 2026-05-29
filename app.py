
import streamlit as st
import pandas as pd
import os

from prompt_runner import (
    run_all_techniques,
    run_batch_test,
    TECHNIQUE_LABELS,
    GROQ_MODELS
)

from evaluator import (
    evaluate_all,
    generate_all_charts,
    get_ranking_table
)

from utils import load_dataset, clear_results


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Prompt Optimization Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM MODERN UI
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f172a, #111827, #1e293b);
    color: white;
}

/* MAIN HEADER */

.main-title {
    font-size: 3rem;
    font-weight: 700;
    color: white;
    margin-bottom: 0;
}

.sub-title {
    font-size: 1.1rem;
    color: #cbd5e1;
    margin-bottom: 2rem;
}

/* GLASS CARDS */

.glass-card {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 22px;
    padding: 20px;
    margin-bottom: 20px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.25);
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(135deg,#2563eb,#4f46e5);
    padding: 18px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 20px rgba(37,99,235,0.3);
    margin-bottom: 15px;
}

.metric-card h2 {
    font-size: 2rem;
    margin-bottom: 0;
}

.metric-card p {
    color: #dbeafe;
    margin-top: 5px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: rgba(15,23,42,0.95);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* BUTTONS */

.stButton>button {
    width: 100%;
    border-radius: 14px;
    border: none;
    padding: 0.8rem 1rem;
    font-weight: 600;
    font-size: 15px;
    background: linear-gradient(135deg,#3b82f6,#8b5cf6);
    color: white;
    transition: 0.3s ease;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(59,130,246,0.4);
}

/* TEXT AREA */

textarea {
    border-radius: 16px !important;
    background: rgba(255,255,255,0.05) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
}

/* EXPANDERS */

.streamlit-expanderHeader {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border-radius: 18px;
    overflow: hidden;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.05);
    border-radius: 14px;
    padding: 10px 20px;
    color: white;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#2563eb,#7c3aed) !important;
}

/* SUCCESS BOX */

.stSuccess {
    border-radius: 14px;
}

/* SCROLLBAR */

::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-thumb {
    background: #4f46e5;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🤖 AI Prompt Assistant")

    st.markdown("---")

    category = st.selectbox(
        "📂 Task Category",
        ["summarization", "coding", "reasoning"]
    )

    model = st.selectbox(
        "🧠 Select Model",
        list(GROQ_MODELS.keys()),
        format_func=lambda x: GROQ_MODELS[x]
    )

    st.markdown("### 🎯 Prompt Techniques")

    selected = []

    for key, label in TECHNIQUE_LABELS.items():
        if st.checkbox(label, value=True):
            selected.append(key)

    st.markdown("---")

    st.markdown("""
    ### 🔑 Setup API

    1. Visit Groq Console  
    2. Generate API Key  
    3. Add inside `.env`
    """)

    st.markdown("---")

    st.markdown("Made with ❤️ using Streamlit + Groq")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 AI Prompt Optimization Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Compare prompt engineering techniques • Evaluate responses • Generate analytics • Powered by Groq</div>',
    unsafe_allow_html=True
)

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🧪 Test",
    "📊 Analytics",
    "📋 Results",
    "📁 Batch"
])

# ============================================================
# TAB 1
# ============================================================

with tab1:

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    st.subheader("📝 Enter Your Prompt")

    examples = {
        "summarization": "What is machine learning and why is it important?",
        "coding": "Write a Python function to reverse a string",
        "reasoning": "A bat and ball cost $1.10 total..."
    }

    user_input = st.text_area(
        "Prompt",
        value=examples.get(category, ""),
        height=160
    )

    col1, col2 = st.columns(2)

    with col1:
        run_btn = st.button("🚀 Run Analysis")

    with col2:
        clear_btn = st.button("🗑️ Clear Results")

    st.markdown('</div>', unsafe_allow_html=True)

    if clear_btn:
        clear_results()
        st.success("Results cleared successfully!")

    if run_btn and user_input.strip():

        with st.spinner("Running prompt techniques..."):

            raw_results = run_all_techniques(
                user_input=user_input,
                category=category,
                model=model,
                selected_techniques=selected
            )

            for r in raw_results:
                r["expected_answer"] = user_input
                r["question"] = user_input

            evaluated = evaluate_all(raw_results)

            best = max(
                evaluated,
                key=lambda x: x["overall_score"]
            )

            st.success(
                f"🏆 Best Technique: {best['technique_label']} "
                f"({best['overall_score']}/100)"
            )

            # METRICS

            cols = st.columns(len(evaluated))

            for col, res in zip(cols, evaluated):

                with col:

                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>{res['technique_label']}</h4>
                        <h2>{res['overall_score']}</h2>
                        <p>Latency: {res['latency_sec']}s</p>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("## 💬 Responses")

            for res in sorted(
                evaluated,
                key=lambda x: x["overall_score"],
                reverse=True
            ):

                with st.expander(
                    f"{res['technique_label']} • {res['overall_score']}/100"
                ):

                    st.write(res["response"])

                    st.markdown("### 📈 Metrics")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Keyword Match",
                        f"{res['keyword_match']*100:.0f}%"
                    )

                    c2.metric(
                        "Coherence",
                        f"{res['coherence']*100:.0f}%"
                    )

                    c3.metric(
                        "Tokens",
                        res["tokens_used"]
                    )

                    st.markdown("### 📋 Prompt Used")

                    st.code(res["prompt_used"])

# ============================================================
# TAB 2
# ============================================================

with tab2:

    st.subheader("📊 Analytics Dashboard")

    if os.path.exists("results/outputs.csv"):

        df = pd.read_csv("results/outputs.csv")

        if len(df) > 0:

            charts = generate_all_charts(
                df.to_dict("records")
            )

            ranking = get_ranking_table(
                df.to_dict("records")
            )

            st.markdown("### 🏆 Rankings")

            st.dataframe(
                ranking,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### 📈 Visual Charts")

            col1, col2 = st.columns(2)

            for i, chart in enumerate(charts):

                if os.path.exists(chart):

                    with (col1 if i % 2 == 0 else col2):

                        st.image(
                            chart,
                            use_container_width=True
                        )

        else:
            st.info("No analytics available.")

# ============================================================
# TAB 3
# ============================================================

with tab3:

    st.subheader("📋 Results")

    if os.path.exists("results/outputs.csv"):

        df = pd.read_csv("results/outputs.csv")

        if len(df) > 0:

            st.dataframe(
                df,
                use_container_width=True
            )

            st.download_button(
                "⬇ Download CSV",
                data=df.to_csv(index=False),
                file_name="results.csv",
                mime="text/csv"
            )

        else:
            st.info("No results found.")

# ============================================================
# TAB 4
# ============================================================

with tab4:

    st.subheader("📁 Batch Testing")

    dataset = load_dataset()

    if dataset:

        df_dataset = pd.DataFrame(dataset)

        st.dataframe(
            df_dataset.head(),
            use_container_width=True
        )

        num_q = st.slider(
            "Questions",
            1,
            min(10, len(df_dataset)),
            3
        )

        if st.button("🚀 Run Batch Test"):

            with st.spinner("Running batch analysis..."):

                questions = df_dataset.to_dict("records")[:num_q]

                results = run_batch_test(
                    questions=questions,
                    model=model,
                    max_questions=num_q
                )

                evaluated = evaluate_all(results)

                ranking = get_ranking_table(evaluated)

                st.success("Batch test completed!")

                st.dataframe(
                    ranking,
                    use_container_width=True
                )

