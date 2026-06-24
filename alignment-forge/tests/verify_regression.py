import sys
import os

# Add parent dir to import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database.db import get_all_models, get_evaluations_for_model

def check_regressions():
    """
    Compares registered models against their base foundation models.
    Blocks deployment (exits with 1) if:
    - Aligned accuracy is lower than baseline parent accuracy (or drops > 5% compared to SFT baseline if DPO)
    - JSON validity drops compared to baseline
    - Tool call accuracy drops compared to baseline
    """
    print("[CI] Running CI Regression & Deployment Safeguard Checks...")
    
    models = get_all_models()
    if len(models) < 2:
        print("[INFO] Insufficient model history for regression checking. Skipping.")
        sys.exit(0)
        
    regressions_detected = False
    
    # We look for models with job_id (aligned models) and check against their parent base models
    for model in models:
        if model["stage"] in ["LoRA", "QLoRA", "DPO"]:
            model_id = model["id"]
            model_name = model["name"]
            base_name = model["base_model"]
            
            # Fetch evaluation records for this model
            evals = get_evaluations_for_model(model_id)
            if not evals:
                continue
                
            model_eval = evals[0] # latest evaluation
            
            # Find the parent base model in registry
            parent_model = None
            for m in models:
                if m["name"] == base_name:
                    parent_model = m
                    break
                    
            if not parent_model:
                # If parent isn't in registry, check against the baseline Meta-Llama entry (first entry)
                for m in models:
                    if m["stage"] == "Base":
                        parent_model = m
                        break
                        
            if parent_model:
                parent_evals = get_evaluations_for_model(parent_model["id"])
                if not parent_evals:
                    continue
                    
                parent_eval = parent_evals[0]
                
                print(f"\n[INSPECT] Comparing aligned model: '{model_name}' against baseline: '{parent_model['name']}'")
                
                # Check 1: Accuracy drop > 5%
                acc_diff = model_eval["accuracy"] - parent_eval["accuracy"]
                print(f"  * Accuracy: {model_eval['accuracy']*100:.1f}% vs. {parent_eval['accuracy']*100:.1f}% (Diff: {acc_diff*100:+.1f}%)")
                if acc_diff < -0.05:
                    print(f"  [FAIL] REGRESSION: Accuracy dropped by {abs(acc_diff)*100:.1f}% (Allowed limit: < 5.0%)")
                    regressions_detected = True
                    
                # Check 2: JSON validity drop
                json_diff = model_eval["json_validity_rate"] - parent_eval["json_validity_rate"]
                print(f"  * JSON Validity: {model_eval['json_validity_rate']*100:.1f}% vs. {parent_eval['json_validity_rate']*100:.1f}% (Diff: {json_diff*100:+.1f}%)")
                if json_diff < 0.0:
                    print("  [FAIL] REGRESSION: JSON validity rate dropped compared to parent baseline.")
                    regressions_detected = True
                    
                # Check 3: Tool accuracy drop
                tool_diff = model_eval["tool_call_accuracy"] - parent_eval["tool_call_accuracy"]
                print(f"  * Tool Call Accuracy: {model_eval['tool_call_accuracy']*100:.1f}% vs. {parent_eval['tool_call_accuracy']*100:.1f}% (Diff: {tool_diff*100:+.1f}%)")
                if tool_diff < 0.0:
                    print("  [FAIL] REGRESSION: Tool call accuracy dropped compared to parent baseline.")
                    regressions_detected = True
                    
    if regressions_detected:
        print("\n[BLOCK] Deployment BLOCKED. Performance regressions detected in aligned models.")
        sys.exit(1)
    else:
        print("\n[PASS] Regression verification passed! All aligned models are ready for continuous deployment.")
        sys.exit(0)

if __name__ == "__main__":
    check_regressions()
