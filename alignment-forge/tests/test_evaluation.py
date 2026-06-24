import sys
import os
import pytest

# Add parent dir to import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.evaluation.metrics import EvaluationMetrics

def test_json_validity():
    valid_json = '{"customer": "Alice", "product": "Laptop", "price": 999}'
    invalid_json = '{"customer": "Alice", "product": "Laptop", "price": 999' # Missing brace
    markdown_wrapped_json = '```json\n{"customer": "Alice", "product": "Laptop", "price": 999}\n```'
    
    assert EvaluationMetrics.calculate_json_validity(valid_json) is True
    assert EvaluationMetrics.calculate_json_validity(invalid_json) is False
    assert EvaluationMetrics.calculate_json_validity(markdown_wrapped_json) is True

def test_extraction_f1():
    gold = {"customer": "Alice", "product": "Laptop", "price": 999}
    pred_exact = {"customer": "Alice", "product": "Laptop", "price": "999"}
    pred_mismatch = {"customer": "Bob", "product": "Laptop", "price": 500}
    
    p_exact, r_exact, f1_exact = EvaluationMetrics.calculate_extraction_f1(gold, pred_exact)
    assert p_exact == 1.0
    assert r_exact == 1.0
    assert f1_exact == 1.0
    
    p_mis, r_mis, f1_mis = EvaluationMetrics.calculate_extraction_f1(gold, pred_mismatch)
    assert p_mis == 1/3
    assert r_mis == 1/3
    assert f1_mis == 1/3

def test_tool_call_accuracy():
    gold_call = {
        "tool": "get_current_weather",
        "arguments": {"location": "Paris", "unit": "celsius"}
    }
    pred_call_exact = {
        "tool": "get_current_weather",
        "arguments": {"location": "Paris", "unit": "celsius"}
    }
    pred_call_wrong_args = {
        "tool": "get_current_weather",
        "arguments": {"location": "London", "unit": "celsius"}
    }
    
    acc_exact = EvaluationMetrics.calculate_tool_call_accuracy(gold_call, pred_call_exact)
    acc_wrong = EvaluationMetrics.calculate_tool_call_accuracy(gold_call, pred_call_wrong_args)
    
    assert acc_exact == 1.0
    assert acc_wrong == 0.75 # Function matches (0.5), 1 of 2 args matches (0.25)

def test_groundedness():
    context = "Alice purchased an iPhone from Apple last night."
    gold_answer = "Alice bought an iPhone."
    hallucinated_answer = "Alice bought a Samsung phone from Samsung in London on Tuesday."
    
    ground_gold, halluc_gold = EvaluationMetrics.calculate_groundedness(context, gold_answer)
    ground_hal, halluc_hal = EvaluationMetrics.calculate_groundedness(context, hallucinated_answer)
    
    assert ground_gold == 1.0
    assert halluc_gold == 0.0
    assert ground_hal < 0.5
    assert halluc_hal > 0.5
