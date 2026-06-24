import streamlit as st
import json
import requests
import time
from backend.database.db import get_all_models
from backend.deployment.api import generate_mock_inference, ChatCompletionRequest, ChatMessage
from frontend.utils import apply_custom_css

# Page Configuration
st.set_page_config(page_title="Playground | AlignmentForge", layout="wide")
apply_custom_css()

# --- Helper Functions (Defined before execution) ---

def is_valid_json_string(text: str) -> bool:
    try:
        clean = text.strip()
        if clean.startswith("```json"): clean = clean[7:]
        if clean.endswith("```"): clean = clean[:-3]
        json.loads(clean.strip())
        return True
    except:
        return False

def call_inference_endpoint(model_id: str, request_data: ChatCompletionRequest) -> str:
    """Attempts to call local FastAPI served endpoint. Falls back to mock function generator on fail."""
    api_url = "http://localhost:8000/v1/chat/completions"
    try:
        res = requests.post(
            api_url, 
            json=request_data.model_dump(), 
            timeout=2.0
        )
        if res.status_code == 200:
            return res.json()["choices"][0]["message"]["content"]
    except Exception:
        # Fallback to local simulator python code
        pass
        
    # Generate mock inference directly
    time.sleep(0.4) # Simulate network/compute overhead
    return generate_mock_inference(request_data.messages[-1].content, request_data)


# --- Page Logic ---

st.title("🎮 Inference Playground")
st.write("Compare LLM response outputs side-by-side. Observe JSON schema formatting constraints and tool call mappings in action.")

# Fetch registered models
models = get_all_models()

if not models:
    st.info("No registered models found. Train a model or seed the database to begin.")
else:
    # Model Selection Columns
    st.subheader("🤖 Configure Model Targets")
    col1, col2 = st.columns(2)
    
    with col1:
        model_a = st.selectbox(
            "Select Model A (Standard / Base)",
            options=[m["id"] for m in models],
            format_func=lambda x: f"{[m['name'] for m in models if m['id'] == x][0]} ({x})",
            index=0
        )
    with col2:
        model_b = st.selectbox(
            "Select Model B (Aligned / Fine-Tuned)",
            options=[m["id"] for m in models],
            format_func=lambda x: f"{[m['name'] for m in models if m['id'] == x][0]} ({x})",
            index=min(2, len(models)-1)
        )

    # Playground Prompt Area
    st.markdown("---")
    st.subheader("📝 Input Context Prompt")
    
    # Pre-populate examples
    example_type = st.selectbox(
        "Load Sample Task Scenario",
        ["Custom Prompt Input", "JSON Extraction Scenario", "Tool Calling Scenario"]
    )
    
    default_prompt = "Hello! Tell me about yourselves."
    if example_type == "JSON Extraction Scenario":
        default_prompt = "Purchase Invoice - John Smith checks out buying a brand new Sony WH-1000XM5 headphones for $349."
    elif example_type == "Tool Calling Scenario":
        default_prompt = "What is the weather forecast for Berlin in celsius?"
        
    prompt_text = st.text_area("Prompt / Context input:", default_prompt, height=100)
    
    # Additional flags
    c_fmt1, c_fmt2 = st.columns(2)
    with c_fmt1:
        req_json = st.checkbox("Require Strict JSON Response Format", value=(example_type == "JSON Extraction Scenario"))
    with c_fmt2:
        req_tools = st.checkbox("Enable Tool Definitions (Functions)", value=(example_type == "Tool Calling Scenario"))

    # Tool configurations if enabled
    tools_list = None
    if req_tools:
        tools_list = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get current weather details for location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                        },
                        "required": ["location"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_stock_quote",
                    "description": "Lookup price details for a stock ticker symbol.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"}
                        },
                        "required": ["symbol"]
                    }
                }
            }
        ]

    # Generate buttons
    if st.button("⚡ Generate Outputs (Side-by-Side)", use_container_width=True):
        col_out_a, col_out_b = st.columns(2)
        
        # Prepare Request Models
        req_a = ChatCompletionRequest(
            model=model_a,
            messages=[ChatMessage(role="user", content=prompt_text)],
            response_format={"type": "json_object"} if req_json else None,
            tools=tools_list
        )
        req_b = ChatCompletionRequest(
            model=model_b,
            messages=[ChatMessage(role="user", content=prompt_text)],
            response_format={"type": "json_object"} if req_json else None,
            tools=tools_list
        )
        
        # Model A Execution
        with col_out_a:
            st.markdown(f"#### Model A Output")
            start_a = time.time()
            out_text_a = call_inference_endpoint(model_a, req_a)
            latency_a = time.time() - start_a
            
            st.markdown(f"⏱️ **Latency:** `{latency_a*1000:.0f} ms` | **JSON Compliant:** `{'Yes ✅' if is_valid_json_string(out_text_a) else 'No ❌'}`")
            st.code(out_text_a, language="json" if is_valid_json_string(out_text_a) else "text")
            
        # Model B Execution
        with col_out_b:
            st.markdown(f"#### Model B Output")
            start_b = time.time()
            out_text_b = call_inference_endpoint(model_b, req_b)
            latency_b = time.time() - start_b
            
            st.markdown(f"⏱️ **Latency:** `{latency_b*1000:.0f} ms` | **JSON Compliant:** `{'Yes ✅' if is_valid_json_string(out_text_b) else 'No ❌'}`")
            st.code(out_text_b, language="json" if is_valid_json_string(out_text_b) else "text")
