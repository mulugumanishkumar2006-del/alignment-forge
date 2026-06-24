import streamlit as st
import time
import os
import tempfile
import json
from backend.database.db import get_all_jobs, get_job, get_job_metrics
from backend.training.pipeline import TrainingPipelineOrchestrator
from frontend.utils import apply_custom_css

# Page configuration
st.set_page_config(page_title="Training Jobs | AlignmentForge", layout="wide")
apply_custom_css()

st.title("🏋️ Train Custom LLM Pipelines")
st.write("Configure hyperparameters, upload datasets, and launch supervised fine-tuning or DPO preference alignment runs.")

# Split UI: Config Form (Left) and Active Job Monitor (Right)
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("🛠️ Run Parameters")
    
    # 1. Main Pipeline Settings
    job_name = st.text_input("Pipeline Name", "llama3-json-extractor-custom")
    base_model = st.selectbox(
        "Base Model Foundation",
        ["meta-llama/Meta-Llama-3-8B", "mistralai/Mistral-7B-v0.1", "Qwen/Qwen2.5-7B", "google/gemma-7b", "microsoft/Phi-3-mini-4k-instruct"]
    )
    
    col_tech, col_stage = st.columns(2)
    with col_tech:
        method = st.selectbox("Training Technique", ["LoRA", "QLoRA", "Full"])
    with col_stage:
        alignment_stage = st.selectbox("Alignment Stage", ["SFT", "DPO"])
        
    # 2. Dataset Selection
    dataset_source = st.radio("Dataset Source", ["Pre-configured Benchmark Datasets", "Upload Custom JSON/JSONL Dataset"])
    
    dataset_name = "JSON Extraction Dataset"
    dataset_path = None
    
    if dataset_source == "Pre-configured Benchmark Datasets":
        dataset_name = st.selectbox(
            "Select Dataset",
            ["JSON Extraction Dataset", "Tool Calling Dataset", "GSM8K Instruction Math", "Ultrachat 200k Conversations", "Intel Orca DPO Pairs"]
        )
    else:
        uploaded_file = st.file_uploader("Upload JSON/JSONL dataset file", type=["json", "jsonl"])
        if uploaded_file is not None:
            # Save uploaded file to temp path
            temp_dir = tempfile.gettempdir()
            temp_path = os.path.join(temp_dir, uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            dataset_path = temp_path
            dataset_name = uploaded_file.name
            st.success(f"Loaded: {uploaded_file.name}")
            
    # 3. Hyperparameters
    st.markdown("**Hyperparameters Config**")
    c1, c2, c3 = st.columns(3)
    with c1:
        lr = st.number_input("Learning Rate", value=2e-4, format="%.e")
        epochs = st.number_input("Num Epochs", min_value=1, max_value=10, value=3)
    with c2:
        batch_size = st.number_input("Per-Device Batch Size", min_value=1, max_value=64, value=4)
        grad_accum = st.number_input("Grad Accum Steps", min_value=1, max_value=32, value=4)
    with c3:
        max_seq_length = st.number_input("Max Seq Length", value=512)
        if method in ["LoRA", "QLoRA"]:
            lora_r = st.number_input("LoRA Rank (r)", value=8)
        else:
            lora_r = 0

    # 4. MLOps Trackers
    st.markdown("**MLOps Tracking Integrations**")
    track_mlflow = st.checkbox("Track in MLflow")
    track_wandb = st.checkbox("Track in Weights & Biases")
    
    # 5. Dual Execution Selection
    st.markdown("**Execution Mode**")
    use_simulation = st.checkbox("Execute in High-Fidelity Simulator Mode", value=True, 
                                 help="Generates logs and mock checkpoints without requiring a high-end GPU cluster.")

    # Launch Button
    if st.button("🚀 Launch Fine-Tuning Pipeline", use_container_width=True):
        # Package config dict
        config_dict = {
            "name": job_name,
            "base_model": base_model,
            "method": method,
            "alignment_stage": alignment_stage,
            "dataset_name": dataset_name,
            "dataset_path": dataset_path,
            "use_simulation": use_simulation,
            "training_params": {
                "learning_rate": lr,
                "num_train_epochs": epochs,
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "max_seq_length": max_seq_length
            },
            "lora_params": {
                "r": lora_r,
                "alpha": lora_r * 2
            } if method in ["LoRA", "QLoRA"] else None,
            "use_mlflow": track_mlflow,
            "use_wandb": track_wandb
        }
        
        # Instantiate orchestrator and launch
        orchestrator = TrainingPipelineOrchestrator(config_dict)
        job_id = orchestrator.run()
        st.session_state["active_job_id"] = job_id
        st.toast(f"Pipeline successfully launched! Job ID: {job_id}")

with col_right:
    st.subheader("📡 Live Pipeline Telemetry")
    
    active_id = st.session_state.get("active_job_id")
    if not active_id:
        # Fallback: display the latest job in the database
        all_jobs = get_all_jobs()
        if all_jobs:
            active_id = all_jobs[0]["id"]
            
    if active_id:
        job_details = get_job(active_id)
        if job_details:
            st.markdown(f"**Job ID:** `{active_id}` | **Pipeline Name:** `{job_details['name']}`")
            st.markdown(f"**Status:** `{job_details['status']}`")
            
            # Progress indicators
            metrics = get_job_metrics(active_id)
            steps = len(metrics)
            total_expected_steps = job_details["hyperparameters"].get("training_params", {}).get("num_train_epochs", 3) * 50
            
            progress = min(steps / total_expected_steps, 1.0) if steps > 0 else 0.0
            
            st.progress(progress, text=f"Pipeline Progress: {progress*100:.1f}%")
            
            # Render step stats
            if metrics:
                latest = metrics[-1]
                c1, c2, c3 = st.columns(3)
                c1.metric("Current Loss", f"{latest['loss']:.4f}")
                c2.metric("Learning Rate", f"{latest['learning_rate']:.2e}")
                c3.metric("Epoch Completed", f"{latest['epoch']:.2f}")
                
            # Log streaming console output
            st.markdown("**Console Log Output**")
            log_container = st.empty()
            
            # Generate styled terminal mock logs
            logs_text = ""
            if job_details["status"] == "RUNNING":
                logs_text += f"[INFO] {job_details['started_at']}: INITIALIZING PIPELINE RUN\n"
                logs_text += f"[INFO] Loading tokenizers and checking tensor requirements...\n"
                if use_simulation:
                    logs_text += f"[WARNING] CUDA unavailable or Simulator mode selected. Running mock training...\n"
                for m in metrics:
                    logs_text += f"[STEP {m['step']}] loss: {m['loss']:.4f} | lr: {m['learning_rate']:.2e} | epoch: {m['epoch']:.2f}\n"
                logs_text += f"[INFO] Training model segments... Processing inputs..."
            elif job_details["status"] == "COMPLETED":
                logs_text += f"[INFO] PIPELINE COMPLETED SUCCESSFULLY\n"
                logs_text += f"[INFO] Saving parameters and configs to model registry...\n"
                logs_text += f"[INFO] Final Model registered: model-{active_id[4:]}\n"
                logs_text += f"[INFO] Starting automatic evaluation sequence...\n"
                logs_text += f"[INFO] Job finished at {job_details['completed_at']}."
            elif job_details["status"] == "FAILED":
                logs_text += f"[ERROR] PIPELINE CRASHED\n"
                logs_text += f"[ERROR] Reason: {job_details.get('error_message', 'Unknown execution crash.')}"
            else:
                logs_text = "[PENDING] Waiting for workers to acquire pipeline task..."
                
            log_container.code(logs_text, language="bash")
            
            # Add manual refresh button to poll status
            if st.button("Refresh Telemetry Stream"):
                st.rerun()
        else:
            st.info("Selected pipeline job not found.")
    else:
        st.info("No active pipeline training jobs. Set parameters and click 'Launch Fine-Tuning Pipeline'.")
