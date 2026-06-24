import os
import json
import logging
from typing import Dict, Any, Optional
from backend.database.db import add_job_metric, update_job_status

logger = logging.getLogger("alignment_forge.tracker")

class ExperimentTracker:
    def __init__(self, job_id: str, name: str, hyperparameters: Dict[str, Any], 
                 use_mlflow: bool = False, use_wandb: bool = False, 
                 mlflow_tracking_uri: Optional[str] = None, wandb_project: Optional[str] = None):
        self.job_id = job_id
        self.name = name
        self.hyperparameters = hyperparameters
        self.use_mlflow = use_mlflow
        self.use_wandb = use_wandb
        
        self.mlflow_run = None
        self.wandb_run = None

        # Setup local training log in file
        self.log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file_path = os.path.join(self.log_dir, f"{job_id}.log")

        # Initialize MLflow if requested
        if self.use_mlflow:
            try:
                import mlflow
                if mlflow_tracking_uri:
                    mlflow.set_tracking_uri(mlflow_tracking_uri)
                mlflow.set_experiment(f"AlignmentForge_{name}")
                self.mlflow_run = mlflow.start_run(run_name=job_id)
                mlflow.log_params(hyperparameters)
                logger.info("MLflow tracking initialized successfully.")
            except Exception as e:
                logger.warning(f"Failed to initialize MLflow: {str(e)}. Falling back to local logging.")
                self.use_mlflow = False

        # Initialize WandB if requested
        if self.use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=wandb_project or "alignment-forge",
                    name=f"{name}-{job_id[:8]}",
                    config=hyperparameters
                )
                logger.info("Weights & Biases tracking initialized successfully.")
            except Exception as e:
                logger.warning(f"Failed to initialize WandB: {str(e)}. Falling back to local logging.")
                self.use_wandb = False

    def log_step(self, step: int, loss: float, learning_rate: float, epoch: float, val_loss: Optional[float] = None):
        """Logs a single step metric to all enabled channels."""
        # 1. Save to SQLite database
        add_job_metric(
            job_id=self.job_id,
            step=step,
            loss=loss,
            val_loss=val_loss,
            learning_rate=learning_rate,
            epoch=epoch
        )

        # 2. Write to local log file
        log_entry = f"Step: {step} | Loss: {loss:.4f} | LR: {learning_rate:.6f} | Epoch: {epoch:.2f}"
        if val_loss is not None:
            log_entry += f" | Val Loss: {val_loss:.4f}"
            
        with open(self.log_file_path, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")

        # 3. Save to MLflow
        if self.use_mlflow and self.mlflow_run:
            try:
                import mlflow
                mlflow.log_metric("loss", loss, step=step)
                mlflow.log_metric("learning_rate", learning_rate, step=step)
                mlflow.log_metric("epoch", epoch, step=step)
                if val_loss is not None:
                    mlflow.log_metric("val_loss", val_loss, step=step)
            except Exception as e:
                logger.error(f"MLflow log_metric failed: {str(e)}")

        # 4. Save to WandB
        if self.use_wandb and self.wandb_run:
            try:
                metrics = {
                    "loss": loss,
                    "learning_rate": learning_rate,
                    "epoch": epoch
                }
                if val_loss is not None:
                    metrics["val_loss"] = val_loss
                self.wandb_run.log(metrics, step=step)
            except Exception as e:
                logger.error(f"WandB log failed: {str(e)}")

    def finalize(self, status: str, error_message: Optional[str] = None, 
                 gpu_usage: float = 0.0, gpu_hours: float = 0.0, checkpoint_size_gb: float = 0.0,
                 started_at: Optional[str] = None, completed_at: Optional[str] = None):
        """Ends the experiment and logs summary metrics."""
        # Compute cost estimation
        # Baseline cost: $1.50 per GPU-hour (e.g. standard A10G/L4 price)
        cost_per_hour = 1.50
        cost_estimate = gpu_hours * cost_per_hour
        
        # 1. Update SQLite job status
        update_job_status(
            job_id=self.job_id,
            status=status,
            started_at=started_at,
            completed_at=completed_at,
            gpu_usage=gpu_usage,
            gpu_hours=gpu_hours,
            cost_estimate=cost_estimate,
            error_message=error_message,
            checkpoint_size_gb=checkpoint_size_gb
        )

        # 2. Finalize MLflow
        if self.use_mlflow and self.mlflow_run:
            try:
                import mlflow
                mlflow.log_metric("gpu_hours", gpu_hours)
                mlflow.log_metric("cost_estimate", cost_estimate)
                mlflow.log_metric("checkpoint_size_gb", checkpoint_size_gb)
                mlflow.end_run(status="FINISHED" if status == "COMPLETED" else "FAILED")
            except Exception as e:
                logger.error(f"Failed to finalize MLflow: {str(e)}")

        # 3. Finalize WandB
        if self.use_wandb and self.wandb_run:
            try:
                import wandb
                self.wandb_run.summary["gpu_hours"] = gpu_hours
                self.wandb_run.summary["cost_estimate"] = cost_estimate
                self.wandb_run.summary["checkpoint_size_gb"] = checkpoint_size_gb
                self.wandb_run.finish(exit_code=0 if status == "COMPLETED" else 1)
            except Exception as e:
                logger.error(f"Failed to finalize WandB: {str(e)}")
