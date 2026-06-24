import sqlite3
import json
import os
import random
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from contextlib import contextmanager

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alignment_forge.db")

@contextmanager
def db_session():
    """Context manager for SQLite connections. Commits on success, rolls back on error, and closes connection."""
    conn = sqlite3.connect(DB_FILE, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    """Initialize database tables and seed if empty."""
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    with db_session() as conn:
        cursor = conn.cursor()
        
        # 1. Jobs Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                method TEXT NOT NULL,
                dataset TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                hyperparameters TEXT,
                gpu_usage REAL,
                gpu_hours REAL,
                cost_estimate REAL,
                error_message TEXT,
                checkpoint_size_gb REAL
            )
        """)
        
        # 2. Metrics Table (Training stats)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                loss REAL,
                val_loss REAL,
                learning_rate REAL,
                epoch REAL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs (id) ON DELETE CASCADE
            )
        """)
        
        # 3. Model Registry Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                job_id TEXT,
                base_model TEXT NOT NULL,
                dataset TEXT NOT NULL,
                stage TEXT NOT NULL,
                created_at TEXT NOT NULL,
                hyperparameters TEXT,
                evaluation_score REAL,
                status TEXT NOT NULL,
                path TEXT
            )
        """)
        
        # 4. Evaluation History Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                eval_date TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1 REAL,
                bleu REAL,
                rouge REAL,
                json_validity_rate REAL,
                tool_call_accuracy REAL,
                reasoning_score REAL,
                hallucination_rate REAL,
                fact_consistency REAL,
                groundedness REAL,
                FOREIGN KEY (model_id) REFERENCES models (id) ON DELETE CASCADE
            )
        """)
        
    # Check if we should seed the database
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM models")
        count = cursor.fetchone()[0]
        if count == 0:
            seed_db()

def seed_db():
    """Seeds the database with high-fidelity production-quality demonstration data."""
    now = datetime.utcnow()
    
    # 1. Base Model Entry
    base_model_id = "model-base-llama3"
    register_model(
        model_id=base_model_id,
        name="meta-llama/Meta-Llama-3-8B",
        version="v1.0.0",
        job_id=None,
        base_model="N/A",
        dataset="N/A",
        stage="Base",
        hyperparameters={},
        path="meta-llama/Meta-Llama-3-8B"
    )
    
    # Record Base Evaluation
    record_evaluation(
        model_id=base_model_id,
        dataset_name="JSON Extraction Benchmark",
        metrics={
            "accuracy": 0.62,
            "precision": 0.58,
            "recall": 0.64,
            "f1": 0.61,
            "bleu": 38.5,
            "rouge": 48.2,
            "json_validity_rate": 0.65,
            "tool_call_accuracy": 0.44,
            "reasoning_score": 0.55,
            "hallucination_rate": 0.32,
            "fact_consistency": 0.68,
            "groundedness": 0.66
        }
    )

    # 2. SFT LoRA Training Job
    job_sft_id = "job-sft-lora-run"
    create_job(
        job_id=job_sft_id,
        name="llama3-sft-json-extraction",
        base_model="meta-llama/Meta-Llama-3-8B",
        method="LoRA",
        dataset="JSON-Extraction-SFT",
        hyperparameters={"r": 8, "alpha": 16, "learning_rate": 2e-4, "epochs": 3}
    )
    
    # Simulated SFT step metrics
    step_metrics_sft = []
    base_loss = 2.5
    for step in range(10, 101, 10):
        progress = step / 100
        loss = base_loss - (base_loss - 0.35) * (progress ** 0.5) + random.uniform(-0.03, 0.03)
        val_loss = loss + 0.12 if step % 20 == 0 else None
        lr = 2e-4 * (1 - progress * 0.8)
        add_job_metric(
            job_id=job_sft_id,
            step=step,
            loss=loss,
            val_loss=val_loss,
            learning_rate=lr,
            epoch=progress * 3
        )
        
    update_job_status(
        job_id=job_sft_id,
        status="COMPLETED",
        started_at=(now - timedelta(hours=3)).isoformat(),
        completed_at=(now - timedelta(hours=2)).isoformat(),
        gpu_usage=88.2,
        gpu_hours=1.5,
        cost_estimate=2.25,
        checkpoint_size_gb=0.18
    )
    
    # Register SFT Model
    model_sft_id = "model-sft-llama3"
    register_model(
        model_id=model_sft_id,
        name="llama3-8b-sft-json",
        version="v1.0.0",
        job_id=job_sft_id,
        base_model="meta-llama/Meta-Llama-3-8B",
        dataset="JSON-Extraction-SFT",
        stage="LoRA",
        hyperparameters={"r": 8, "alpha": 16, "learning_rate": 2e-4},
        path=f"./checkpoints/llama3-sft-json-extraction/final"
    )
    
    # Record SFT evaluation
    record_evaluation(
        model_id=model_sft_id,
        dataset_name="JSON Extraction Benchmark",
        metrics={
            "accuracy": 0.84,
            "precision": 0.83,
            "recall": 0.85,
            "f1": 0.84,
            "bleu": 62.1,
            "rouge": 74.5,
            "json_validity_rate": 0.87,
            "tool_call_accuracy": 0.72,
            "reasoning_score": 0.80,
            "hallucination_rate": 0.14,
            "fact_consistency": 0.86,
            "groundedness": 0.85
        }
    )

    # 3. DPO Alignment Job
    job_dpo_id = "job-dpo-run"
    create_job(
        job_id=job_dpo_id,
        name="llama3-dpo-json-alignment",
        base_model="llama3-8b-sft-json",
        method="QLoRA",
        dataset="Intel-Orca-DPO-Pairs",
        hyperparameters={"beta": 0.1, "learning_rate": 5e-6, "epochs": 1}
    )
    
    # DPO Step Metrics
    base_loss_dpo = 0.55
    for step in range(10, 51, 10):
        progress = step / 50
        loss = base_loss_dpo - (base_loss_dpo - 0.12) * (progress ** 0.6) + random.uniform(-0.01, 0.01)
        val_loss = loss + 0.05 if step % 20 == 0 else None
        lr = 5e-6 * (1 - progress * 0.9)
        add_job_metric(
            job_id=job_dpo_id,
            step=step,
            loss=loss,
            val_loss=val_loss,
            learning_rate=lr,
            epoch=progress
        )
        
    update_job_status(
        job_id=job_dpo_id,
        status="COMPLETED",
        started_at=(now - timedelta(hours=1)).isoformat(),
        completed_at=now.isoformat(),
        gpu_usage=91.4,
        gpu_hours=1.0,
        cost_estimate=1.50,
        checkpoint_size_gb=0.12
    )

    # Register DPO Model
    model_dpo_id = "model-dpo-llama3"
    register_model(
        model_id=model_dpo_id,
        name="llama3-8b-dpo-json",
        version="v1.0.0",
        job_id=job_dpo_id,
        base_model="llama3-8b-sft-json",
        dataset="Intel-Orca-DPO-Pairs",
        stage="DPO",
        hyperparameters={"beta": 0.1, "learning_rate": 5e-6},
        path=f"./checkpoints/llama3-dpo-json-alignment/final"
    )
    
    # Record DPO evaluation
    record_evaluation(
        model_id=model_dpo_id,
        dataset_name="JSON Extraction Benchmark",
        metrics={
            "accuracy": 0.91,
            "precision": 0.90,
            "recall": 0.92,
            "f1": 0.91,
            "bleu": 78.4,
            "rouge": 86.9,
            "json_validity_rate": 0.96,
            "tool_call_accuracy": 0.88,
            "reasoning_score": 0.88,
            "hallucination_rate": 0.04,
            "fact_consistency": 0.96,
            "groundedness": 0.95
        }
    )

# --- Job Operations ---

def create_job(job_id: str, name: str, base_model: str, method: str, dataset: str, hyperparameters: Dict[str, Any]) -> Dict[str, Any]:
    with db_session() as conn:
        cursor = conn.cursor()
        created_at = datetime.utcnow().isoformat()
        cursor.execute(
            """INSERT INTO jobs (id, name, base_model, method, dataset, status, created_at, hyperparameters)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, name, base_model, method, dataset, "PENDING", created_at, json.dumps(hyperparameters))
        )
    return {"id": job_id, "name": name, "status": "PENDING", "created_at": created_at}

def update_job_status(job_id: str, status: str, started_at: Optional[str] = None, completed_at: Optional[str] = None, 
                      gpu_usage: Optional[float] = None, gpu_hours: Optional[float] = None, 
                      cost_estimate: Optional[float] = None, error_message: Optional[str] = None, 
                      checkpoint_size_gb: Optional[float] = None):
    with db_session() as conn:
        cursor = conn.cursor()
        updates = ["status = ?"]
        params = [status]
        
        if started_at:
            updates.append("started_at = ?")
            params.append(started_at)
        if completed_at:
            updates.append("completed_at = ?")
            params.append(completed_at)
        if gpu_usage is not None:
            updates.append("gpu_usage = ?")
            params.append(gpu_usage)
        if gpu_hours is not None:
            updates.append("gpu_hours = ?")
            params.append(gpu_hours)
        if cost_estimate is not None:
            updates.append("cost_estimate = ?")
            params.append(cost_estimate)
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)
        if checkpoint_size_gb is not None:
            updates.append("checkpoint_size_gb = ?")
            params.append(checkpoint_size_gb)
            
        params.append(job_id)
        cursor.execute(f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?", params)

def add_job_metric(job_id: str, step: int, loss: Optional[float] = None, val_loss: Optional[float] = None, 
                   learning_rate: Optional[float] = None, epoch: Optional[float] = None):
    with db_session() as conn:
        cursor = conn.cursor()
        timestamp = datetime.utcnow().isoformat()
        cursor.execute(
            """INSERT INTO metrics (job_id, step, loss, val_loss, learning_rate, epoch, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (job_id, step, loss, val_loss, learning_rate, epoch, timestamp)
        )

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        if not row:
            return None
        res = dict(row)
        res["hyperparameters"] = json.loads(res["hyperparameters"]) if res["hyperparameters"] else {}
        return res

def get_all_jobs() -> List[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs ORDER BY created_at DESC")
        rows = cursor.fetchall()
        result = []
        for r in rows:
            res = dict(r)
            res["hyperparameters"] = json.loads(res["hyperparameters"]) if res["hyperparameters"] else {}
            result.append(res)
        return result

def get_job_metrics(job_id: str) -> List[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM metrics WHERE job_id = ? ORDER BY step ASC", (job_id,))
        return [dict(r) for r in cursor.fetchall()]

# --- Model Registry Operations ---

def register_model(model_id: str, name: str, version: str, base_model: str, dataset: str, 
                   stage: str, hyperparameters: Dict[str, Any], path: str, job_id: Optional[str] = None) -> Dict[str, Any]:
    with db_session() as conn:
        cursor = conn.cursor()
        created_at = datetime.utcnow().isoformat()
        cursor.execute(
            """INSERT INTO models (id, name, version, job_id, base_model, dataset, stage, created_at, hyperparameters, evaluation_score, status, path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (model_id, name, version, job_id, base_model, dataset, stage, created_at, json.dumps(hyperparameters), None, "ACTIVE", path)
        )
    return {"id": model_id, "name": name, "version": version, "stage": stage, "created_at": created_at}

def get_registered_model(model_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM models WHERE id = ?", (model_id,))
        row = cursor.fetchone()
        if not row:
            return None
        res = dict(row)
        res["hyperparameters"] = json.loads(res["hyperparameters"]) if res["hyperparameters"] else {}
        return res

def get_all_models() -> List[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM models ORDER BY created_at DESC")
        rows = cursor.fetchall()
        result = []
        for r in rows:
            res = dict(r)
            res["hyperparameters"] = json.loads(res["hyperparameters"]) if res["hyperparameters"] else {}
            result.append(res)
        return result

def update_model_evaluation_score(model_id: str, score: float):
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE models SET evaluation_score = ? WHERE id = ?", (score, model_id))

# --- Evaluation Operations ---

def record_evaluation(model_id: str, dataset_name: str, metrics: Dict[str, float]) -> Dict[str, Any]:
    with db_session() as conn:
        cursor = conn.cursor()
        eval_date = datetime.utcnow().isoformat()
        cursor.execute(
            """INSERT INTO evaluations (
                model_id, eval_date, dataset_name, accuracy, precision, recall, f1, 
                bleu, rouge, json_validity_rate, tool_call_accuracy, reasoning_score, 
                hallucination_rate, fact_consistency, groundedness
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                model_id, eval_date, dataset_name,
                metrics.get("accuracy"), metrics.get("precision"), metrics.get("recall"), metrics.get("f1"),
                metrics.get("bleu"), metrics.get("rouge"), metrics.get("json_validity_rate"),
                metrics.get("tool_call_accuracy"), metrics.get("reasoning_score"),
                metrics.get("hallucination_rate"), metrics.get("fact_consistency"), metrics.get("groundedness")
            )
        )
        
        # Update the model's overall score with the primary evaluation accuracy/score
        primary_score = metrics.get("accuracy") or metrics.get("json_validity_rate") or metrics.get("tool_call_accuracy") or 0.0
        cursor.execute("UPDATE models SET evaluation_score = ? WHERE id = ?", (primary_score, model_id))
        
    return {"model_id": model_id, "eval_date": eval_date, "dataset_name": dataset_name}

def get_evaluations_for_model(model_id: str) -> List[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM evaluations WHERE model_id = ? ORDER BY eval_date DESC", (model_id,))
        return [dict(r) for r in cursor.fetchall()]

def get_all_evaluations() -> List[Dict[str, Any]]:
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT e.*, m.name as model_name, m.version as model_version, m.stage as model_stage
            FROM evaluations e
            JOIN models m ON e.model_id = m.id
            ORDER BY e.eval_date DESC
        """)
        return [dict(r) for r in cursor.fetchall()]

# Initialize database when module loaded
init_db()
