import streamlit as st
import os
import sys

# Add project root to path to ensure backend imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set Streamlit Page Config
st.set_page_config(
    page_title="AlignmentForge | LLM Alignment Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling Injection
st.markdown("""
<style>
    /* Main theme customization */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0E1117;
        color: #E2E8F0;
    }
    
    h1, h2, h3 {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    
    /* Glowing metric card */
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #6366F1;
    }
    .metric-val {
        font-size: 36px;
        font-weight: 700;
        color: #6366F1;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 14px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Custom banner */
    .banner {
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 50%, #C084FC 100%);
        padding: 40px;
        border-radius: 16px;
        margin-bottom: 30px;
        color: white;
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Main Banner
st.markdown("""
<div class="banner">
    <h1 style="margin:0; font-size: 40px; font-weight: 700; letter-spacing: -0.5px;">AlignmentForge ⚡</h1>
    <p style="margin: 10px 0 0 0; font-size: 18px; opacity: 0.9;">Enterprise LLM Fine-Tuning & Direct Preference Optimization (DPO) Platform</p>
</div>
""", unsafe_allow_html=True)

st.write("Welcome to **AlignmentForge**, the production MLOps orchestrator for custom LLM alignment. Fine-tune open-source foundations (Llama 3, Mistral, Qwen, Gemma, Phi), enforce strict JSON structures, align model preferences with DPO, and track regressions via automated benchmarks.")

# Cluster Status Section
st.header("⚡ System Telemetry & Cluster Status")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-val">84.2%</div>
        <div class="metric-label">GPU Memory Load</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-val">12 GB/s</div>
        <div class="metric-label">Inference Throughput</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-val">6</div>
        <div class="metric-label">Registered Models</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-val">$0.024</div>
        <div class="metric-label">Est. Cost per Prompt</div>
    </div>
    """, unsafe_allow_html=True)

# System architecture overview
st.markdown("---")
st.subheader("🛠️ Platform Architecture Flow")
st.markdown("""
```mermaid
graph TD
    A[Unstructured Text / Preference Pairs] --> B[Dataset Validator & Loader]
    B --> C[Configurable SFT / DPO Trainer]
    C --> D[PEFT LoRA / QLoRA adapters]
    D --> E[SQLite Registry / MLflow Tracker]
    E --> F[Benchmark Evaluation Suite]
    F --> G[FastAPI Serving Endpoint]
    G --> H[Streamlit UI Playground]
```
""", unsafe_allow_html=True)

st.info("👈 Use the sidebar navigation menu to launch training jobs, view experiment dashboards, check metrics evaluations, browse the model registry, and play in the inference playground.")
