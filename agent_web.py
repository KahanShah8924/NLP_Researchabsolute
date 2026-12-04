"""Streamlit Web Application: Adaptive Code-Mixed Sentiment Engine with Persistent Memory.

Features:
- Real-time unknown text sentiment analysis (Positive / Negative / Neutral)
- 4-stage reasoning pipeline (Perception -> Memory Retrieval -> Inference -> Synthesis)
- Interactive Active Learning feedback loop (Confirm, Correct, Teach new slang)
- Memory Bank Explorer (Inspect, filter, search, and manage remembered knowledge)
- Semantic Slang Lexicon management
- Batch processing for dataset evaluation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_memory import AgentMemoryEngine, AgentThoughtTrace
from src.predict import available_models, load_predictor


# Page configuration
st.set_page_config(
    page_title="Adaptive Sentiment Engine | Hinglish NLP",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Styling
st.markdown(
    """
    <style>
    /* Custom High-End Styling */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    code, pre, .mono-font {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Container & Sidebar Background */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0d1322 0%, #07090e 100%);
        color: #f1f5f9;
    }

    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    section[data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }

    /* Secondary action buttons */
    div.stButton > button:not([kind="primary"]) {
        background: rgba(30, 41, 59, 0.6) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    div.stButton > button:not([kind="primary"]):hover {
        background: rgba(51, 65, 85, 0.8) !important;
        border-color: rgba(99, 102, 241, 0.4) !important;
        color: #ffffff !important;
        transform: translateY(-1px);
    }

    /* Primary button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%) !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.45) !important;
        transform: translateY(-1px);
    }

    /* Inputs */
    textarea.stTextArea, div[data-baseweb="input"] input, div[data-baseweb="select"] > div {
        background-color: #111827 !important;
        color: #f8fafc !important;
        border-color: rgba(255, 255, 255, 0.12) !important;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, #6366f1, #38bdf8, #10b981);
    }
    .hero-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 4px 10px;
        border-radius: 9999px;
        margin-bottom: 8px;
    }
    .hero-tag-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: #38bdf8;
        box-shadow: 0 0 8px #38bdf8;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        margin: 0;
    }
    .hero-subtitle {
        margin: 6px 0 0 0;
        color: #94a3b8;
        font-size: 0.92rem;
        line-height: 1.5;
        max-width: 850px;
    }

    /* Cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 20px;
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: rgba(99, 102, 241, 0.35);
    }
    .card-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #94a3b8;
        margin-bottom: 8px;
    }

    /* Sentiment Status Badges */
    .sentiment-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 18px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1.15rem;
        letter-spacing: 0.03em;
    }
    .sentiment-positive {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .sentiment-negative {
        background: rgba(244, 63, 94, 0.15);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    .sentiment-neutral {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .dot-positive {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        box-shadow: 0 0 8px #10b981;
    }
    .dot-negative {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #f43f5e;
        box-shadow: 0 0 8px #f43f5e;
    }
    .dot-neutral {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #f59e0b;
        box-shadow: 0 0 8px #f59e0b;
    }

    /* Probability Bar */
    .prob-track {
        background: rgba(30, 41, 59, 0.6);
        border-radius: 6px;
        height: 10px;
        width: 100%;
        overflow: hidden;
        margin-top: 6px;
    }
    .prob-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.4s ease;
    }

    /* Pipeline Stage Blocks */
    .stage-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    .stage-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    .stage-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #818cf8;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        padding: 2px 8px;
        border-radius: 6px;
    }
    .stage-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.01em;
    }

    /* Modern Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(17, 24, 39, 0.7);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 500;
        font-size: 0.9rem;
        padding: 0 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        font-weight: 600;
    }

    /* Status Pills */
    .pill-tag {
        display: inline-block;
        padding: 3px 9px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 6px;
        background: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.25);
    }
    .pill-source {
        display: inline-block;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 4px;
        background: rgba(148, 163, 184, 0.15);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_memory_engine() -> AgentMemoryEngine:
    return AgentMemoryEngine()


@st.cache_resource(show_spinner="Initializing trained classification model…")
def get_predictor(model_name: str):
    return load_predictor(model_name)


# Initialize Engine
memory_engine = get_memory_engine()
models_available = available_models()

# Sidebar: System Configuration & State
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 0 16px 0;">
            <div style="font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #6366f1;">
                System Control
            </div>
            <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff; letter-spacing: -0.02em;">
                Model Parameters
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not models_available:
        st.error("No model checkpoints located in models directory.")
        st.stop()

    selected_model = st.selectbox(
        "Base Classifier Architecture",
        list(models_available.keys()),
        index=0,
        format_func=lambda x: x.replace("_", " ").title(),
        help="Select the underlying neural or statistical representation model.",
    )
    predictor = get_predictor(selected_model)

    st.markdown("---")
    st.markdown(
        """
        <div class="card-label">Knowledge Repository Metrics</div>
        """,
        unsafe_allow_html=True,
    )
    
    stats = memory_engine.get_stats()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card" style="padding: 12px; margin-bottom: 8px;">
                <div class="card-label" style="font-size: 0.65rem;">Total Episodes</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #f8fafc;">{stats['total_episodes']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card" style="padding: 12px; margin-bottom: 8px;">
                <div class="card-label" style="font-size: 0.65rem;">Lexicon Terms</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #f8fafc;">{stats['total_slang_entries']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="metric-card" style="padding: 12px; margin-bottom: 12px;">
            <div class="card-label" style="font-size: 0.65rem;">Human Corrections</div>
            <div style="font-size: 1.35rem; font-weight: 800; color: #38bdf8;">{stats['user_corrected']}</div>
            <div style="font-size: 0.72rem; color: #64748b; margin-top: 4px;">Direct supervisor overrides</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Storage: `{stats['storage_file']}`")

    st.markdown("---")
    if st.button("Synchronize Memory from Disk", use_container_width=True):
        memory_engine.load()
        st.toast("Memory store synchronized successfully.")
        st.rerun()

    if st.button("Reset Knowledge to Seed State", use_container_width=True):
        memory_engine.episodes = []
        memory_engine.slang_lexicon = {}
        memory_engine.bootstrap_default_knowledge()
        memory_engine.save()
        st.toast("Restored initial knowledge seed.")
        st.rerun()


# Main View Header Banner
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-tag">
            <span class="hero-tag-dot"></span>
            Multilingual NLP System • Hinglish & Regional Code-Switching
        </div>
        <h1 class="hero-title">Adaptive Sentiment Intelligence Engine</h1>
        <p class="hero-subtitle">
            Robust code-mixed sentiment analysis combining deep contextual representations with persistent episodic memory and Bayesian knowledge fusion for novel and colloquial text.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Navigation Tabs
tab_analyze, tab_memory, tab_teach, tab_batch = st.tabs([
    "Real-Time Inference",
    "Knowledge Bank Explorer",
    "Slang & Dialect Lexicon",
    "Batch Dataset Evaluation",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: Real-Time Inference
# ─────────────────────────────────────────────────────────────────────────────
with tab_analyze:
    col_input, col_examples = st.columns([3, 2])

    with col_examples:
        st.markdown("<div class=\"card-label\">Curated Test Samples</div>", unsafe_allow_html=True)
        sample_prompts = [
            "Movie ekdum mast thi bhai, paisa vasool!",
            "Delivery bahut slow thi, mood kharab ho gaya.",
            "Bhai camera quality zabardast hai but battery normal hai.",
            "Ye update bilkul ghanta kaam nahi karta, chindi app.",
            "Faadu performance tha actor ka, loved it",
            "Product theek thaak hai, kaam chalau experience.",
        ]
        chosen_sample = None
        for s in sample_prompts:
            if st.button(s, key=f"btn_{s[:20]}", use_container_width=True):
                chosen_sample = s

    with col_input:
        default_val = chosen_sample or st.session_state.get("current_text", "Movie ekdum mast thi bhai, paisa vasool!")
        user_text = st.text_area(
            "Input Text (Hinglish, Romanized Hindi, English, or Dialect):",
            value=default_val,
            height=125,
            placeholder="Type any sentence containing mixed language, transliterated Hindi, or informal slang...",
        )
        analyze_clicked = st.button("Run Inference & Analysis", type="primary", use_container_width=True)

    if user_text:
        # Run inference through reasoning pipeline
        trace = memory_engine.analyze_and_reason(user_text, predictor)

        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
        st.markdown("<div class=\"card-label\">Classification Verdict & Signal Decomposition</div>", unsafe_allow_html=True)

        # Verdict Cards
        v_col1, v_col2, v_col3 = st.columns([2, 2, 3])

        label_class = f"sentiment-{trace.final_label}"
        dot_class = f"dot-{trace.final_label}"

        with v_col1:
            st.markdown(
                f"""
                <div class="metric-card" style="text-align: center; height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center;">
                    <div class="card-label">Final Consensus Verdict</div>
                    <div style="margin: 8px 0;">
                        <span class="sentiment-pill {label_class}">
                            <span class="{dot_class}"></span>
                            {trace.final_label.upper()}
                        </span>
                    </div>
                    <div style="margin-top: 8px; font-weight: 700; color: #f8fafc; font-size: 1.15rem;">
                        {trace.final_confidence:.1%} <span style="font-size: 0.8rem; font-weight: 500; color: #94a3b8;">Calibrated Confidence</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with v_col2:
            source_display = trace.decision_source.replace("_", " ").title()
            st.markdown(
                f"""
                <div class="metric-card" style="height: 100%;">
                    <div class="card-label">Decision Routing</div>
                    <div style="margin-top: 6px; font-size: 0.95rem; color: #94a3b8;">
                        Base Model Output:<br>
                        <span style="color: #ffffff; font-weight: 600; font-size: 1.05rem;">{trace.base_model_prediction['label'].title()}</span>
                        <span style="color: #64748b; font-size: 0.85rem;">({trace.base_model_prediction['confidence']:.1%})</span>
                    </div>
                    <div style="margin-top: 12px; font-size: 0.95rem; color: #94a3b8;">
                        Knowledge Signal:<br>
                        <span class="pill-tag" style="margin-top: 4px;">{source_display}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with v_col3:
            # Polished Probability Meter
            probs = trace.knowledge_adjusted_probabilities
            p_pos = probs.get("positive", 0.0)
            p_neu = probs.get("neutral", 0.0)
            p_neg = probs.get("negative", 0.0)

            st.markdown(
                f"""
                <div class="metric-card" style="height: 100%;">
                    <div class="card-label">Posterior Probability Distribution</div>
                    <div style="margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 600;">
                            <span style="color: #34d399;">Positive</span>
                            <span>{p_pos:.1%}</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {p_pos*100}%; background-color: #10b981;"></div>
                        </div>
                    </div>
                    <div style="margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 600;">
                            <span style="color: #fbbf24;">Neutral</span>
                            <span>{p_neu:.1%}</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {p_neu*100}%; background-color: #f59e0b;"></div>
                        </div>
                    </div>
                    <div>
                        <div style="display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 600;">
                            <span style="color: #fb7185;">Negative</span>
                            <span>{p_neg:.1%}</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: {p_neg*100}%; background-color: #f43f5e;"></div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Reasoning Pipeline Details
        st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
        with st.expander("Reasoning Pipeline & Inspection Trace", expanded=True):
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.4); border-left: 3px solid #6366f1; padding: 12px 16px; border-radius: 4px; margin-bottom: 16px; font-size: 0.92rem; color: #cbd5e1;">
                    <strong style="color: #f8fafc;">Decision Summary:</strong> {trace.explanation}
                </div>
                """,
                unsafe_allow_html=True,
            )

            p_col1, p_col2 = st.columns(2)

            with p_col1:
                # Stage 1: Linguistic Perception
                perc = trace.perception
                st.markdown(
                    f"""
                    <div class="stage-card">
                        <div class="stage-header">
                            <span class="stage-number">STAGE 01</span>
                            <span class="stage-title">Linguistic Perception & Decomposition</span>
                        </div>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.85rem;">
                            <div style="color: #94a3b8;">Total Word Tokens: <strong style="color: #f1f5f9;">{perc.get('total_words', 0)}</strong></div>
                            <div style="color: #94a3b8;">English Ratio: <strong style="color: #38bdf8;">{perc.get('english_ratio', 0.0):.0%}</strong></div>
                            <div style="color: #94a3b8;">Romanized Hindi: <strong style="color: #a78bfa;">{perc.get('hindi_ratio', 0.0):.0%}</strong></div>
                            <div style="color: #94a3b8;">Slang / Transliterated: <strong style="color: #34d399;">{perc.get('mixed_or_slang_ratio', 0.0):.0%}</strong></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Stage 2: Knowledge Retrieval
                st.markdown(
                    """
                    <div class="stage-card">
                        <div class="stage-header">
                            <span class="stage-number">STAGE 02</span>
                            <span class="stage-title">Episodic & Lexical Knowledge Retrieval</span>
                        </div>
                    """,
                    unsafe_allow_html=True,
                )
                
                if trace.recalled_slang:
                    st.markdown("<div style='font-size: 0.8rem; font-weight: 700; color: #94a3b8; margin-bottom: 6px;'>Recognized Slang Terms:</div>", unsafe_allow_html=True)
                    for sl in trace.recalled_slang:
                        st.markdown(
                            f"- `<span style='color:#38bdf8;'>{sl['phrase']}</span>` → **{sl['label'].upper()}** (weight: {sl['weight']}) &mdash; *{sl['notes']}*",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No matching terms in active semantic slang lexicon.")

                if trace.recalled_episodes:
                    st.markdown("<div style='font-size: 0.8rem; font-weight: 700; color: #94a3b8; margin: 10px 0 6px 0;'>Nearest Historical Episodes:</div>", unsafe_allow_html=True)
                    for ep in trace.recalled_episodes:
                        src_label = "User Override" if ep["source"] == "user_corrected" else "Verified Case"
                        st.markdown(
                            f"- <span class='pill-source'>{src_label}</span> `{ep['raw_text']}` &rarr; **{ep['label'].upper()}** *(Similarity: {ep['similarity']:.0%})*",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No strongly similar episodes found in memory. Processed as a novel sentence pattern.")

                st.markdown("</div>", unsafe_allow_html=True)

            with p_col2:
                # Stage 3: Bayesian Fusion
                st.markdown(
                    f"""
                    <div class="stage-card">
                        <div class="stage-header">
                            <span class="stage-number">STAGE 03</span>
                            <span class="stage-title">Bayesian Knowledge Fusion</span>
                        </div>
                        <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.6;">
                            <div>Base Model Priors: <code style="color: #cbd5e1;">{trace.base_model_prediction['probabilities']}</code></div>
                            <div>Posterior Probabilities: <code style="color: #cbd5e1;">{trace.knowledge_adjusted_probabilities}</code></div>
                            <div>Fusion Mechanism: <strong style="color: #f1f5f9;">{trace.decision_source}</strong></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Stage 4: Linguistic Normalization
                st.markdown(
                    f"""
                    <div class="stage-card">
                        <div class="stage-header">
                            <span class="stage-number">STAGE 04</span>
                            <span class="stage-title">Linguistic Normalization & Preprocessing</span>
                        </div>
                        <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.6;">
                            <div>Raw Input: <code style="color: #cbd5e1;">{trace.input_text}</code></div>
                            <div style="margin-top: 4px;">Normalized Form: <code style="color: #38bdf8;">{trace.cleaned_text}</code></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Active Feedback / Continuous Learning Panel
        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="hero-banner" style="padding: 20px 24px; margin-bottom: 0;">
                <div class="card-label">Active Learning & Knowledge Augmentation</div>
                <div style="font-size: 0.9rem; color: #94a3b8; margin-bottom: 16px;">
                    Provide ground-truth feedback to store this sentence in persistent episodic memory. Future predictions will dynamically recall your supervision.
                </div>
            """,
            unsafe_allow_html=True,
        )

        fb_col1, fb_col2 = st.columns([1, 2])
        with fb_col1:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("Confirm Classification", type="secondary", use_container_width=True):
                memory_engine.remember_feedback(
                    user_text,
                    trace.final_label,
                    source="user_confirmed",
                    notes="Verified via Analyst UI",
                )
                st.toast(f"Confirmed '{trace.final_label}' saved to memory.")
                st.rerun()

        with fb_col2:
            with st.form("correction_form"):
                st.markdown("<span style='font-size: 0.85rem; font-weight: 600; color: #e2e8f0;'>Override / Correct Sentiment:</span>", unsafe_allow_html=True)
                correct_label = st.selectbox(
                    "Target Classification",
                    ["positive", "negative", "neutral"],
                    index=["positive", "negative", "neutral"].index(
                        trace.final_label if trace.final_label in ["positive", "negative", "neutral"] else "neutral"
                    ),
                    label_visibility="collapsed",
                )
                reason_note = st.text_input(
                    "Linguistic Rationale / Context",
                    placeholder="e.g. Sarcasm, regional colloquial meaning, negation context",
                )
                submit_correction = st.form_submit_button("Update Knowledge Base", use_container_width=True)

                if submit_correction:
                    memory_engine.remember_feedback(
                        user_text,
                        correct_label,
                        source="user_corrected",
                        notes=reason_note or f"Supervised override from {trace.final_label} to {correct_label}",
                    )
                    st.toast(f"Knowledge updated: Associated with '{correct_label}'.")
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Knowledge Bank Explorer
# ─────────────────────────────────────────────────────────────────────────────
with tab_memory:
    st.markdown(
        """
        <div style="margin-bottom: 16px;">
            <h3 style="margin: 0; color: #f8fafc; font-size: 1.3rem;">Persistent Episodic Knowledge Base</h3>
            <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 0.9rem;">
                Browse, filter, and audit verified cases, human corrections, and foundational exemplar episodes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mem_filter = st.radio(
        "Filter Episodes by Provenance:",
        ["All", "user_corrected", "user_confirmed", "bootstrap"],
        horizontal=True,
    )

    filtered_episodes = memory_engine.episodes
    if mem_filter != "All":
        filtered_episodes = [ep for ep in filtered_episodes if ep.source == mem_filter]

    st.caption(f"Displaying {len(filtered_episodes)} memory records")

    if filtered_episodes:
        data_table = []
        for ep in reversed(filtered_episodes):
            data_table.append(
                {
                    "ID": ep.id,
                    "Raw Text": ep.raw_text,
                    "Sentiment": ep.label.upper(),
                    "Source": ep.source,
                    "Notes": ep.notes,
                    "Timestamp": ep.timestamp[:19].replace("T", " "),
                }
            )
        st.dataframe(pd.DataFrame(data_table), use_container_width=True, height=380)

        # Episode deletion
        with st.expander("Remove an Episode Record"):
            ep_to_delete = st.selectbox(
                "Select Episode ID to remove:",
                [ep.id for ep in filtered_episodes],
                format_func=lambda i: f"ID: {i} | {[e.raw_text for e in filtered_episodes if e.id == i][0][:45]}...",
            )
            if st.button("Delete Selected Record", type="primary"):
                if memory_engine.delete_episode(ep_to_delete):
                    st.toast(f"Record {ep_to_delete} purged from memory.")
                    st.rerun()
    else:
        st.info("No memory episodes matched the selected filter criteria.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Slang & Dialect Lexicon
# ─────────────────────────────────────────────────────────────────────────────
with tab_teach:
    st.markdown(
        """
        <div style="margin-bottom: 16px;">
            <h3 style="margin: 0; color: #f8fafc; font-size: 1.3rem;">Vernacular Slang & Dialect Lexicon</h3>
            <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 0.9rem;">
                Register domain-specific colloquialisms, informal Hindi/English slang, idioms, and their prior polarity weights.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_add, col_list = st.columns([2, 3])

    with col_add:
        with st.form("add_slang_form"):
            st.markdown("<div class=\"card-label\">Register New Slang Term</div>", unsafe_allow_html=True)
            slang_phrase = st.text_input("Phrase / Token", placeholder="e.g. bawaal, faadu, dhansu, bogus")
            slang_label = st.selectbox("Sentiment Polarity", ["positive", "negative", "neutral"])
            slang_weight = st.slider("Influence Weight", min_value=0.1, max_value=1.0, value=0.85, step=0.05)
            slang_notes = st.text_input("Context Notes", placeholder="e.g. Regional slang for mind-blowing")
            add_slang_submitted = st.form_submit_button("Register Slang Entry", use_container_width=True)

            if add_slang_submitted and slang_phrase:
                memory_engine.teach_slang(slang_phrase, slang_label, slang_weight, slang_notes)
                st.toast(f"Registered '{slang_phrase}' as {slang_label}.")
                st.rerun()

    with col_list:
        st.markdown(f"<div class=\"card-label\">Active Lexicon Registry ({len(memory_engine.slang_lexicon)} terms)</div>", unsafe_allow_html=True)
        slang_df = pd.DataFrame(
            [
                {
                    "Phrase": entry.phrase,
                    "Sentiment": entry.label.upper(),
                    "Weight": entry.weight,
                    "Notes": entry.notes,
                }
                for entry in sorted(memory_engine.slang_lexicon.values(), key=lambda x: x.phrase)
            ]
        )
        st.dataframe(slang_df, use_container_width=True, height=420)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: Batch Dataset Evaluation
# ─────────────────────────────────────────────────────────────────────────────
with tab_batch:
    st.markdown(
        """
        <div style="margin-bottom: 16px;">
            <h3 style="margin: 0; color: #f8fafc; font-size: 1.3rem;">Batch Inference & Knowledge Evaluation</h3>
            <p style="margin: 4px 0 0 0; color: #94a3b8; font-size: 0.9rem;">
                Process batches of unseen text rows to evaluate model predictions alongside memory retrieval signals.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload CSV file (must include a 'text' column)", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if "text" not in df.columns:
                st.error("Uploaded CSV format requires a 'text' column header.")
            else:
                num_rows = min(50, len(df))
                st.caption(f"Loaded {len(df)} records. Processing initial batch of {num_rows} records...")
                sample_df = df.head(num_rows).copy()

                results = []
                for _, row in sample_df.iterrows():
                    txt = str(row["text"])
                    tr = memory_engine.analyze_and_reason(txt, predictor)
                    results.append(
                        {
                            "text": txt,
                            "predicted_label": tr.final_label,
                            "confidence": round(tr.final_confidence, 4),
                            "decision_source": tr.decision_source,
                            "recalled_slang_count": len(tr.recalled_slang),
                            "recalled_episodes_count": len(tr.recalled_episodes),
                            "explanation": tr.explanation,
                        }
                    )
                res_df = pd.DataFrame(results)
                st.dataframe(res_df, use_container_width=True)

                st.download_button(
                    "Export Results (CSV)",
                    res_df.to_csv(index=False).encode("utf-8"),
                    "sentiment_evaluation_results.csv",
                    "text/csv",
                    use_container_width=True,
                )
        except Exception as err:
            st.error(f"Error parsing batch CSV: {err}")
