import re
import json
from collections import Counter
from typing import Dict, Any, List, Union, Tuple

class EvaluationMetrics:
    @staticmethod
    def calculate_json_validity(output_text: str) -> bool:
        """Checks if the output text contains a valid parseable JSON object."""
        try:
            clean_text = output_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            clean_text = clean_text.strip()
            json.loads(clean_text)
            return True
        except Exception:
            return False

    @staticmethod
    def calculate_extraction_f1(gold_dict: Dict[str, Any], pred_dict: Dict[str, Any]) -> Tuple[float, float, float]:
        """Calculates Precision, Recall, and F1 score for key-value extraction matching."""
        if not gold_dict:
            return 0.0, 0.0, 0.0
        if not pred_dict:
            return 0.0, 0.0, 0.0

        matched = 0
        for k, v in gold_dict.items():
            if k in pred_dict:
                # Direct string/number match or lowercased string match
                val_gold = str(v).strip().lower()
                val_pred = str(pred_dict[k]).strip().lower()
                if val_gold == val_pred:
                    matched += 1

        precision = matched / len(pred_dict) if len(pred_dict) > 0 else 0.0
        recall = matched / len(gold_dict) if len(gold_dict) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1

    @staticmethod
    def calculate_tool_call_accuracy(gold_call: Dict[str, Any], pred_call: Dict[str, Any]) -> float:
        """
        Validates a tool call.
        Checks:
        1. Tool function name matches exactly (0.5 score)
        2. Tool arguments keys and values match (0.5 score)
        """
        score = 0.0
        gold_tool = gold_call.get("tool") or gold_call.get("name") or gold_call.get("function", {}).get("name")
        pred_tool = pred_call.get("tool") or pred_call.get("name") or pred_call.get("function", {}).get("name")
        
        if not gold_tool or not pred_tool:
            return 0.0
            
        if str(gold_tool).strip().lower() == str(pred_tool).strip().lower():
            score += 0.5
            
        gold_args = gold_call.get("arguments") or gold_call.get("args") or gold_call.get("function", {}).get("arguments") or {}
        pred_args = pred_call.get("arguments") or pred_call.get("args") or pred_call.get("function", {}).get("arguments") or {}
        
        if isinstance(gold_args, str):
            try: gold_args = json.loads(gold_args)
            except: gold_args = {}
        if isinstance(pred_args, str):
            try: pred_args = json.loads(pred_args)
            except: pred_args = {}
            
        if gold_args and pred_args:
            # Check key-value matches
            matched_args = 0
            for k, v in gold_args.items():
                if k in pred_args and str(v).strip().lower() == str(pred_args[k]).strip().lower():
                    matched_args += 1
            arg_score = matched_args / len(gold_args) if len(gold_args) > 0 else 1.0
            score += 0.5 * arg_score
        elif not gold_args and not pred_args:
            score += 0.5
            
        return score

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple tokenizer."""
        return re.findall(r'\w+', text.lower())

    @classmethod
    def calculate_bleu(cls, reference: str, candidate: str) -> float:
        """Basic sentence-level BLEU-4 implementation using unigram/bigram overlap."""
        ref_tokens = cls.tokenize(reference)
        cand_tokens = cls.tokenize(candidate)
        
        if not ref_tokens or not cand_tokens:
            return 0.0
            
        # BLEU 1-gram
        ref_counts = Counter(ref_tokens)
        cand_counts = Counter(cand_tokens)
        
        overlap = 0
        for token, count in cand_counts.items():
            overlap += min(count, ref_counts.get(token, 0))
            
        bleu1 = overlap / len(cand_tokens)
        
        # Brevity penalty
        c_len = len(cand_tokens)
        r_len = len(ref_tokens)
        if c_len > r_len:
            bp = 1.0
        else:
            bp = math_exp = float(c_len - r_len) / c_len if c_len > 0 else 0.0
            import math
            bp = math.exp(math_exp)
            
        # Return scaled BLEU (1-gram serves as simple baseline metric)
        return bp * bleu1 * 100.0

    @classmethod
    def calculate_rouge_l(cls, reference: str, candidate: str) -> float:
        """Calculates ROUGE-L (Longest Common Subsequence)."""
        ref_tokens = cls.tokenize(reference)
        cand_tokens = cls.tokenize(candidate)
        
        m = len(ref_tokens)
        n = len(cand_tokens)
        
        if m == 0 or n == 0:
            return 0.0
            
        # Standard LCS dynamic programming table
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref_tokens[i-1] == cand_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
                    
        lcs = dp[m][n]
        
        precision = lcs / n
        recall = lcs / m
        
        if precision + recall > 0:
            f1 = (2 * precision * recall) / (precision + recall)
            return f1 * 100.0
        return 0.0

    @classmethod
    def calculate_groundedness(cls, context: str, answer: str) -> Tuple[float, float]:
        """
        Measures fact consistency and groundedness.
        Extracts numbers and capitalized entities from the answer, 
        and checks if they are present in the context.
        Returns: (groundedness_score, hallucination_rate)
        """
        # Find numeric entities
        numbers = re.findall(r'\b\d+\b', answer)
        # Find capitalized words (excluding start of sentences loosely)
        words = re.findall(r'\b[A-Z][a-z]+\b', answer)
        
        entities = list(set(numbers + words))
        if not entities:
            # If no entities, it is assumed fully grounded
            return 1.0, 0.0
            
        context_lower = context.lower()
        grounded_count = 0
        
        for ent in entities:
            if ent.lower() in context_lower:
                grounded_count += 1
                
        groundedness = grounded_count / len(entities)
        hallucination_rate = 1.0 - groundedness
        
        return groundedness, hallucination_rate
