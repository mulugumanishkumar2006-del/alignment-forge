import yaml
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field, field_validator

class LoraConfig(BaseModel):
    r: int = Field(default=8, ge=1)
    alpha: int = Field(default=16, ge=1)
    target_modules: List[str] = Field(default=["q_proj", "v_proj"])
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    bias: str = Field(default="none")

class TrainingParameters(BaseModel):
    learning_rate: float = Field(default=2e-5, gt=0.0)
    num_train_epochs: int = Field(default=3, ge=1)
    per_device_train_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    weight_decay: float = Field(default=0.01, ge=0.0)
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=100, ge=1)
    eval_steps: int = Field(default=50, ge=1)
    evaluation_strategy: str = Field(default="steps")
    save_total_limit: int = Field(default=2, ge=1)
    max_seq_length: int = Field(default=512, ge=1)
    fp16: bool = Field(default=True)
    bf16: bool = Field(default=False)

class DpoParameters(BaseModel):
    beta: float = Field(default=0.1, gt=0.0)
    max_prompt_length: int = Field(default=256, ge=1)
    max_length: int = Field(default=512, ge=1)
    loss_type: str = Field(default="sigmoid")

class TrainingJobConfig(BaseModel):
    name: str = Field(..., min_length=1)
    base_model: str = Field(..., min_length=1)
    method: str = Field(default="LoRA") # Full, LoRA, QLoRA
    alignment_stage: str = Field(default="SFT") # SFT, DPO
    dataset_name: str = Field(..., min_length=1)
    dataset_path: Optional[str] = None
    use_simulation: bool = Field(default=False)
    
    training_params: TrainingParameters = Field(default_factory=TrainingParameters)
    lora_params: Optional[LoraConfig] = Field(default_factory=LoraConfig)
    dpo_params: Optional[DpoParameters] = Field(default_factory=DpoParameters)
    
    use_mlflow: bool = Field(default=False)
    use_wandb: bool = Field(default=False)
    mlflow_tracking_uri: Optional[str] = None
    wandb_project: Optional[str] = None

    @field_validator("method")
    @classmethod
    def validate_method(cls, v):
        allowed = ["Full", "LoRA", "QLoRA"]
        if v not in allowed:
            raise ValueError(f"Method must be one of {allowed}")
        return v

    @field_validator("alignment_stage")
    @classmethod
    def validate_alignment_stage(cls, v):
        allowed = ["SFT", "DPO"]
        if v not in allowed:
            raise ValueError(f"Alignment stage must be one of {allowed}")
        return v

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainingJobConfig":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, yaml_path: str):
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(), f)
