import streamlit as st
import pandas as pd
import json
from backend.database.db import get_all_models, get_job
from frontend.utils import apply_custom_css

# Page Configuration
st.set_page_config(page_title="Model Registry | AlignmentForge", layout="wide")
apply_custom_css()

st.title("🗄️ Model Registry")
st.write("Track version lineage, hyperparameters, checkpoint file locations, and status flags of registered LLMs.")

models = get_all_models()

if not models:
    st.info("No models registered in the system registry.")
else:
    df_models = pd.DataFrame(models)
    
    # Prettify table
    df_models_view = df_models[["id", "name", "version", "stage", "base_model", "dataset", "evaluation_score", "status", "created_at"]]
    
    st.subheader("📋 Registered Models & Lineage")
    st.dataframe(
        df_models_view,
        column_config={
            "id": "Model ID",
            "name": "Model Name",
            "version": "Version Tag",
            "stage": "Alignment Stage",
            "base_model": "Parent Model",
            "dataset": "Training Source",
            "evaluation_score": st.column_config.NumberColumn("Benchmark Score", format="%.2f"),
            "status": "Deployment Status",
            "created_at": "Registration Date"
        },
        hide_index=True,
        use_container_width=True
    )

    # Detailed Inspect Section
    st.markdown("---")
    st.subheader("🔍 Inspect Model Details & Hyperparameter Lineage")
    
    selected_model_id = st.selectbox(
        "Select Model to Inspect",
        options=df_models["id"].tolist(),
        format_func=lambda x: f"{df_models[df_models['id'] == x]['name'].values[0]} ({x})"
    )
    
    if selected_model_id:
        m_details = df_models[df_models["id"] == selected_model_id].iloc[0]
        
        c_left, c_right = st.columns(2)
        
        with c_left:
            st.markdown(f"### 🏷️ `{m_details['name']}` Metadata")
            st.write(f"**Model ID:** `{m_details['id']}`")
            st.write(f"**Version:** `{m_details['version']}`")
            st.write(f"**Fine-Tuning Stage:** `{m_details['stage']}`")
            st.write(f"**Storage Path:** `{m_details['path']}`")
            st.write(f"**Base Foundation Model:** `{m_details['base_model']}`")
            st.write(f"**Lineage Job ID:** `{m_details['job_id'] or 'N/A'}`")
            
        with c_right:
            st.markdown("### ⚙️ Training Hyperparameters Config")
            
            # Print hyperparams beautifully
            hparams = m_details["hyperparameters"]
            if isinstance(hparams, str):
                try:
                    hparams = json.loads(hparams)
                except:
                    pass
            
            if hparams:
                st.json(hparams)
            else:
                st.info("No hyperparameter metadata found for this registry model.")
                
        # Link back to parent job details if exists
        if m_details["job_id"]:
            parent_job = get_job(m_details["job_id"])
            if parent_job:
                st.markdown("---")
                st.markdown("#### 🔗 Parent Training Job Information")
                c_job1, c_job2, c_job3 = st.columns(3)
                c_job1.write(f"**Job Name:** {parent_job['name']}")
                c_job2.write(f"**Training Method:** {parent_job['method']}")
                c_job3.write(f"**Compute Cost (Est):** ${parent_job.get('cost_estimate', 0.0):.2f} USD")
