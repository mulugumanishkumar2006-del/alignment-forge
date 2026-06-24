import sys
import os
import pytest
import time
from typing import Dict, Any

# Add parent dir to import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.training.config import TrainingJobConfig
from backend.training.pipeline import TrainingPipelineOrchestrator
from backend.database.db import get_job, get_job_metrics, get_evaluations_for_model

def test_config_validation():
    config_dict = {
        "name": "test-job-run",
        "base_model": "phi-2",
        "method": "LoRA",
        "alignment_stage": "SFT",
        "dataset_name": "JSON Extraction Dataset",
        "use_simulation": True,
        "training_params": {
            "learning_rate": 2e-5,
            "num_train_epochs": 1
        }
    }
    
    config = TrainingJobConfig(**config_dict)
    assert config.name == "test-job-run"
    assert config.lora_params is not None
    assert config.lora_params.r == 8
    
    # Validation constraint check
    with pytest.raises(ValueError):
        # Invalid method type
        TrainingJobConfig(
            name="test",
            base_model="phi-2",
            method="RLHF_INVALID",
            dataset_name="test"
        )

def test_pipeline_orchestration_simulation():
    config_dict = {
        "name": "test-pipeline-simulation",
        "base_model": "phi-2",
        "method": "LoRA",
        "alignment_stage": "SFT",
        "dataset_name": "JSON Extraction Dataset",
        "use_simulation": True,
        "training_params": {
            "learning_rate": 2e-5,
            "num_train_epochs": 1
        }
    }
    
    orchestrator = TrainingPipelineOrchestrator(config_dict)
    job_id = orchestrator.run()
    
    assert job_id.startswith("job-")
    
    # Wait for the background simulation thread to finish
    # The simulation thread sleeps 0.08s * 50 steps = 4 seconds
    max_wait = 10
    start_time = time.time()
    completed = False
    
    while time.time() - start_time < max_wait:
        job = get_job(job_id)
        if job and job["status"] in ["COMPLETED", "FAILED"]:
            completed = True
            break
        time.sleep(1.0)
        
    assert completed is True
    job_final = get_job(job_id)
    assert job_final["status"] == "COMPLETED"
    assert job_final["gpu_usage"] > 0
    assert job_final["cost_estimate"] > 0
    
    # Verify metrics were populated
    metrics = get_job_metrics(job_id)
    assert len(metrics) > 0
    assert metrics[0]["loss"] > 0
    
    # Verify model is registered and evaluated
    model_id = f"model-{job_id[4:]}"
    evals = get_evaluations_for_model(model_id)
    assert len(evals) > 0
    assert evals[0]["accuracy"] > 0.70
