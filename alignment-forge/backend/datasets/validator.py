import json
from typing import Dict, List, Any, Tuple, Optional

class DatasetValidator:
    @staticmethod
    def validate_sft_format(data: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validates SFT dataset format.
        Supported formats:
        1. Conversation format: {"messages": [{"role": "user"|"assistant"|"system", "content": "..."}]}
        2. Instruction format: {"instruction": "...", "input": "...", "output": "..."}
        """
        errors = []
        if not isinstance(data, list):
            return False, ["Dataset must be a list of records."]
        
        for idx, record in enumerate(data):
            if "messages" in record:
                messages = record["messages"]
                if not isinstance(messages, list):
                    errors.append(f"Record {idx}: 'messages' must be a list.")
                    continue
                if len(messages) < 1:
                    errors.append(f"Record {idx}: 'messages' is empty.")
                    continue
                for msg_idx, msg in enumerate(messages):
                    if not isinstance(msg, dict):
                        errors.append(f"Record {idx}, message {msg_idx}: must be a dictionary.")
                        continue
                    if "role" not in msg or "content" not in msg:
                        errors.append(f"Record {idx}, message {msg_idx}: must contain 'role' and 'content'.")
                        continue
                    if msg["role"] not in ["system", "user", "assistant"]:
                        errors.append(f"Record {idx}, message {msg_idx}: 'role' must be 'system', 'user', or 'assistant'.")
            elif "instruction" in record:
                if not isinstance(record["instruction"], str) or not record["instruction"].strip():
                    errors.append(f"Record {idx}: 'instruction' must be a non-empty string.")
                if "output" not in record or not isinstance(record["output"], str) or not record["output"].strip():
                    errors.append(f"Record {idx}: 'output' must be a non-empty string.")
                if "input" in record and not isinstance(record["input"], str):
                    errors.append(f"Record {idx}: 'input' must be a string.")
            else:
                errors.append(f"Record {idx}: must contain either 'messages' or 'instruction' keys.")
                
            if len(errors) >= 10:
                errors.append("Too many errors found. Validation truncated.")
                break
                
        return len(errors) == 0, errors

    @staticmethod
    def validate_dpo_format(data: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validates DPO format.
        Requires: {"prompt": "...", "chosen": "...", "rejected": "..."}
        Or conversational: {"prompt": "...", "chosen": [{"role": ..., "content": ...}], "rejected": [{"role": ..., "content": ...}]}
        """
        errors = []
        if not isinstance(data, list):
            return False, ["Dataset must be a list of records."]
            
        for idx, record in enumerate(data):
            for key in ["prompt", "chosen", "rejected"]:
                if key not in record:
                    errors.append(f"Record {idx}: missing key '{key}'.")
                    continue
            
            if len(errors) >= 10:
                errors.append("Too many errors found. Validation truncated.")
                break
                
        return len(errors) == 0, errors

    @staticmethod
    def validate_json_extraction_format(data: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Validates that the outputs of an SFT dataset are valid JSON.
        """
        errors = []
        if not isinstance(data, list):
            return False, ["Dataset must be a list of records."]
            
        for idx, record in enumerate(data):
            output_text = ""
            if "messages" in record:
                # Get the last assistant message
                msgs = record["messages"]
                if isinstance(msgs, list) and msgs:
                    last_msg = msgs[-1]
                    if isinstance(last_msg, dict) and last_msg.get("role") == "assistant":
                        output_text = last_msg.get("content", "")
            elif "output" in record:
                output_text = record["output"]
            
            if not output_text:
                errors.append(f"Record {idx}: No assistant output found to validate.")
                continue
                
            # Attempt to parse as JSON
            try:
                # Strip potential markdown code blocks
                clean_text = output_text.strip()
                if clean_text.startswith("```json"):
                    clean_text = clean_text[7:]
                if clean_text.endswith("```"):
                    clean_text = clean_text[:-3]
                clean_text = clean_text.strip()
                
                json.loads(clean_text)
            except json.JSONDecodeError as e:
                errors.append(f"Record {idx}: Output is not valid JSON. Error: {str(e)}")
                
            if len(errors) >= 10:
                errors.append("Too many errors found. Validation truncated.")
                break
                
        return len(errors) == 0, errors
