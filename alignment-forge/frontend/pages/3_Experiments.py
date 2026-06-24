import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from backend.database.db import get_all_jobs, get_job_metrics
from frontend.utils import apply_custom_css, plot_loss_curve, plot_learning_rate_decay

# Page Configuration
st.set_page_config(page_title="Experiments | AlignmentForge", layout="wide")
apply_custom_css()

st.title("🔬 Experiment Board")
st.write("Compare training loss, validation metrics, and training trajectories across multiple historical runs.")

# Fetch all jobs to select from
jobs = get_all_jobs()

if not jobs:
    st.info("No training runs found in registry database.")
else:
    # 1. Selector for single job details
    st.subheader("📊 Single Run Analytics")
    job_options = {f"{j['name']} ({j['id']})": j['id'] for j in jobs}
    selected_job_label = st.selectbox("Select Pipeline Run", list(job_options.keys()))
    selected_job_id = job_options[selected_job_label]
    
    # Load metrics for single job
    metrics = get_job_metrics(selected_job_id)
    
    if metrics:
        df_metrics = pd.DataFrame(metrics)
        
        c1, c2 = st.columns(2)
        with c1:
            fig_loss = plot_loss_curve(df_metrics)
            st.plotly_chart(fig_loss, use_container_width=True)
        with c2:
            fig_lr = plot_learning_rate_decay(df_metrics)
            st.plotly_chart(fig_lr, use_container_width=True)
    else:
        st.warning("No step metrics recorded for this training job.")

    # 2. Multi-Run Overlay Comparisons
    st.markdown("---")
    st.subheader("🔀 Multi-Run Loss Overlay")
    st.write("Compare loss convergence trajectories side-by-side by overlaying multiple runs.")
    
    selected_job_ids = st.multiselect(
        "Select Runs to Overlay",
        options=list(job_options.values()),
        format_func=lambda x: [k for k, v in job_options.items() if v == x][0],
        default=[j['id'] for j in jobs[:2]] if len(jobs) >= 2 else [j['id'] for j in jobs]
    )
    
    if selected_job_ids:
        fig_overlay = go.Figure()
        
        # Color palette for overlay lines
        colors = ["#6366F1", "#EC4899", "#10B981", "#F59E0B", "#EF4444", "#3B82F6"]
        
        for idx, j_id in enumerate(selected_job_ids):
            run_metrics = get_job_metrics(j_id)
            run_details = [j for j in jobs if j['id'] == j_id][0]
            if run_metrics:
                df_run = pd.DataFrame(run_metrics)
                color = colors[idx % len(colors)]
                fig_overlay.add_trace(go.Scatter(
                    x=df_run["step"],
                    y=df_run["loss"],
                    mode="lines",
                    name=f"{run_details['name']} ({j_id[:8]})",
                    line=dict(color=color, width=2)
                ))
                
        fig_overlay.update_layout(
            title="Training Loss Comparison Overlay",
            xaxis_title="Step",
            yaxis_title="Loss",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            xaxis=dict(gridcolor="#334155"),
            yaxis=dict(gridcolor="#334155"),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        
        st.plotly_chart(fig_overlay, use_container_width=True)
    else:
        st.info("Select one or more runs to generate the overlay chart.")

    # 3. Runs Hyperparameter Comparison Grid
    st.markdown("---")
    st.subheader("⚙️ Hyperparameters Comparison Grid")
    
    if selected_job_ids:
        comparison_data = []
        for j_id in selected_job_ids:
            j = [job for job in jobs if job['id'] == j_id][0]
            hparams = j.get("hyperparameters", {})
            
            # Support both nested config formats and flat seeded formats
            train_params = hparams.get("training_params", {}) if isinstance(hparams.get("training_params"), dict) else {}
            lora_params = hparams.get("lora_params", {}) if isinstance(hparams.get("lora_params"), dict) else {}
            
            alignment_stage = hparams.get("alignment_stage") or j.get("alignment_stage") or ("DPO" if "dpo" in j["name"].lower() else "SFT")
            lr = train_params.get("learning_rate") or hparams.get("learning_rate") or "N/A"
            epochs = train_params.get("num_train_epochs") or hparams.get("epochs") or "N/A"
            batch_size = train_params.get("per_device_train_batch_size") or hparams.get("batch_size") or "N/A"
            lora_r_val = lora_params.get("r") or hparams.get("r") or "N/A"
            
            comparison_data.append({
                "Run ID": j["id"],
                "Name": j["name"],
                "Model Base": j["base_model"],
                "Technique": j["method"],
                "Stage": alignment_stage,
                "LR": lr,
                "Epochs": epochs,
                "Batch Size": batch_size,
                "LoRA Rank": lora_r_val,
                "Status": j["status"],
                "GPU Hours": j.get("gpu_hours") or 0.0,
                "Checkpoint (GB)": j.get("checkpoint_size_gb") or 0.0
            })
            
        df_comp = pd.DataFrame(comparison_data)
        st.dataframe(df_comp, hide_index=True, use_container_width=True)
