import os
import torch
import logging
from typing import Dict, Any, Optional, List
from backend.training.config import TrainingJobConfig

logger = logging.getLogger("alignment_forge.trainer")

class HFTrainerWrapper:
    """Wrapper class for Hugging Face Training Pipelines (SFT/DPO/LoRA/QLoRA)."""
    
    @staticmethod
    def setup_model_and_tokenizer(config: TrainingJobConfig):
        """Loads and configures base model, quantization, and LoRA adapters."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        
        logger.info(f"Loading tokenizer for base model: {config.base_model}")
        tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model_kwargs = {}
        
        # 1. Handle QLoRA (4-bit Quantization)
        if config.method == "QLoRA":
            logger.info("Configuring QLoRA 4-bit quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if config.training_params.bf16 else torch.float16
            )
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        elif config.method == "LoRA":
            # LoRA without 4-bit quantization (can run on fp16/bf16/fp32)
            model_kwargs["device_map"] = "auto"
            if config.training_params.bf16:
                model_kwargs["torch_dtype"] = torch.bfloat16
            elif config.training_params.fp16:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            # Full fine-tuning
            model_kwargs["device_map"] = "auto"
            
        logger.info(f"Loading base model: {config.base_model}")
        model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
        
        # Prepare QLoRA model for training
        if config.method == "QLoRA":
            model = prepare_model_for_kbit_training(model)
            
        # 2. Handle LoRA/QLoRA adapter configuration
        if config.method in ["LoRA", "QLoRA"] and config.lora_params:
            logger.info("Applying LoRA parameters to base model...")
            peft_config = LoraConfig(
                r=config.lora_params.r,
                lora_alpha=config.lora_params.alpha,
                target_modules=config.lora_params.target_modules,
                lora_dropout=config.lora_params.dropout,
                bias=config.lora_params.bias,
                task_type="CAUSAL_LM"
            )
            model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()
            
        return model, tokenizer

    @classmethod
    def train_sft(cls, config: TrainingJobConfig, dataset: List[Dict[str, Any]], tracker):
        """Runs Supervised Fine-Tuning (SFT) training loop."""
        from transformers import TrainingArguments
        from trl import SFTTrainer
        from datasets import Dataset
        
        logger.info("Preparing SFT training...")
        model, tokenizer = cls.setup_model_and_tokenizer(config)
        
        # Convert List of Dicts to HF Dataset
        hf_dataset = Dataset.from_list(dataset)
        
        # Split train/eval
        split_dataset = hf_dataset.train_test_split(test_size=0.1)
        train_data = split_dataset["train"]
        eval_data = split_dataset["test"]
        
        output_dir = f"./checkpoints/{config.name}_{config.alignment_stage}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Build training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=config.training_params.learning_rate,
            num_train_epochs=config.training_params.num_train_epochs,
            per_device_train_batch_size=config.training_params.per_device_train_batch_size,
            gradient_accumulation_steps=config.training_params.gradient_accumulation_steps,
            weight_decay=config.training_params.weight_decay,
            logging_steps=config.training_params.logging_steps,
            save_steps=config.training_params.save_steps,
            eval_steps=config.training_params.eval_steps,
            evaluation_strategy=config.training_params.evaluation_strategy,
            save_total_limit=config.training_params.save_total_limit,
            fp16=config.training_params.fp16,
            bf16=config.training_params.bf16,
            report_to="none"
        )
        
        # Custom logging callback to feed our Experiment Tracker
        from transformers import TrainerCallback
        class SQLiteTrackerCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    step = state.global_step
                    loss = logs.get("loss", 0.0)
                    lr = logs.get("learning_rate", 0.0)
                    epoch = state.epoch
                    val_loss = logs.get("eval_loss")
                    tracker.log_step(step=step, loss=loss, learning_rate=lr, epoch=epoch, val_loss=val_loss)
                    
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_data,
            eval_dataset=eval_data,
            dataset_text_field="output" if "output" in train_data.features else None, # fallback for plain text
            max_seq_length=config.training_params.max_seq_length,
            tokenizer=tokenizer,
            callbacks=[SQLiteTrackerCallback()]
        )
        
        logger.info("Starting SFT training...")
        trainer.train()
        
        # Save model and tokenizer
        final_model_path = os.path.join(output_dir, "final")
        trainer.save_model(final_model_path)
        tokenizer.save_pretrained(final_model_path)
        logger.info(f"SFT model successfully saved to: {final_model_path}")
        
        # Calculate size of checkpoint in GB
        checkpoint_size_gb = 0.0
        for dirpath, _, filenames in os.walk(final_model_path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                checkpoint_size_gb += os.path.getsize(fp) / (1024**3)
                
        return final_model_path, checkpoint_size_gb

    @classmethod
    def train_dpo(cls, config: TrainingJobConfig, dataset: List[Dict[str, Any]], tracker):
        """Runs Direct Preference Optimization (DPO) training loop."""
        from transformers import TrainingArguments, AutoModelForCausalLM
        from trl import DPOTrainer
        from datasets import Dataset
        
        logger.info("Preparing DPO training...")
        model, tokenizer = cls.setup_model_and_tokenizer(config)
        
        # Load reference model (DPO requires a frozen policy reference model)
        # For simplicity and GPU efficiency, we can load a separate copy or turn off adapters
        logger.info(f"Loading reference model: {config.base_model}")
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            torch_dtype=torch.bfloat16 if config.training_params.bf16 else torch.float16,
            device_map="auto"
        )
        
        hf_dataset = Dataset.from_list(dataset)
        split_dataset = hf_dataset.train_test_split(test_size=0.1)
        train_data = split_dataset["train"]
        eval_data = split_dataset["test"]
        
        output_dir = f"./checkpoints/{config.name}_{config.alignment_stage}"
        os.makedirs(output_dir, exist_ok=True)
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=config.training_params.learning_rate,
            num_train_epochs=config.training_params.num_train_epochs,
            per_device_train_batch_size=config.training_params.per_device_train_batch_size,
            gradient_accumulation_steps=config.training_params.gradient_accumulation_steps,
            weight_decay=config.training_params.weight_decay,
            logging_steps=config.training_params.logging_steps,
            save_steps=config.training_params.save_steps,
            eval_steps=config.training_params.eval_steps,
            evaluation_strategy=config.training_params.evaluation_strategy,
            save_total_limit=config.training_params.save_total_limit,
            fp16=config.training_params.fp16,
            bf16=config.training_params.bf16,
            report_to="none"
        )
        
        from transformers import TrainerCallback
        class SQLiteTrackerCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    step = state.global_step
                    loss = logs.get("loss", 0.0)
                    lr = logs.get("learning_rate", 0.0)
                    epoch = state.epoch
                    val_loss = logs.get("eval_loss")
                    tracker.log_step(step=step, loss=loss, learning_rate=lr, epoch=epoch, val_loss=val_loss)

        trainer = DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=training_args,
            beta=config.dpo_params.beta if config.dpo_params else 0.1,
            train_dataset=train_data,
            eval_dataset=eval_data,
            tokenizer=tokenizer,
            max_length=config.dpo_params.max_length if config.dpo_params else 512,
            max_prompt_length=config.dpo_params.max_prompt_length if config.dpo_params else 256,
            callbacks=[SQLiteTrackerCallback()]
        )
        
        logger.info("Starting DPO training...")
        trainer.train()
        
        final_model_path = os.path.join(output_dir, "final")
        trainer.save_model(final_model_path)
        tokenizer.save_pretrained(final_model_path)
        logger.info(f"DPO model successfully saved to: {final_model_path}")
        
        checkpoint_size_gb = 0.0
        for dirpath, _, filenames in os.walk(final_model_path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                checkpoint_size_gb += os.path.getsize(fp) / (1024**3)
                
        return final_model_path, checkpoint_size_gb
