import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import List, Dict, Any

def apply_custom_css():
    """Applies unified premium CSS theme across pages."""
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        /* Metric card widget styling */
        div[data-testid="stMetricValue"] {
            font-size: 32px !important;
            font-weight: 700 !important;
            color: #6366F1 !important;
        }
        
        div[data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
            font-size: 13px !important;
            text-transform: uppercase !important;
            letter-spacing: 0.5px !important;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
            border-right: 1px solid #1E293B !important;
        }
        
        /* Premium custom containers */
        .card {
            background-color: #1E293B;
            border: 1px solid #334155;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 15px;
        }
        
        .accent-text {
            color: #A855F7;
            font-weight: 600;
        }
    </style>
    """, unsafe_allow_html=True)

def plot_loss_curve(metrics_df: pd.DataFrame) -> go.Figure:
    """Plots training and validation loss curves using Plotly."""
    fig = go.Figure()
    
    if "loss" in metrics_df.columns:
        fig.add_trace(go.Scatter(
            x=metrics_df["step"],
            y=metrics_df["loss"],
            mode="lines+markers",
            name="Training Loss",
            line=dict(color="#6366F1", width=2),
            marker=dict(size=4)
        ))
        
    if "val_loss" in metrics_df.columns and not metrics_df["val_loss"].isna().all():
        fig.add_trace(go.Scatter(
            x=metrics_df["step"],
            y=metrics_df["val_loss"],
            mode="lines+markers",
            name="Validation Loss",
            line=dict(color="#EC4899", width=2, dash="dash"),
            marker=dict(size=4)
        ))
        
    fig.update_layout(
        title="Training Progression (Loss vs Step)",
        xaxis_title="Training Step",
        yaxis_title="Loss",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
        legend=dict(x=0.8, y=0.9),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    
    return fig

def plot_learning_rate_decay(metrics_df: pd.DataFrame) -> go.Figure:
    """Plots learning rate decay over steps."""
    fig = go.Figure()
    
    if "learning_rate" in metrics_df.columns:
        fig.add_trace(go.Scatter(
            x=metrics_df["step"],
            y=metrics_df["learning_rate"],
            mode="lines",
            name="Learning Rate",
            line=dict(color="#10B981", width=2)
        ))
        
    fig.update_layout(
        title="Learning Rate Schedule",
        xaxis_title="Step",
        yaxis_title="Learning Rate",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    
    return fig

def plot_model_comparison(results_df: pd.DataFrame, metric_name: str) -> go.Figure:
    """Bar chart comparing different models on a specific evaluation metric."""
    fig = px.bar(
        results_df,
        x="model_name",
        y=metric_name,
        color="model_stage",
        title=f"Model Comparison: {metric_name.replace('_', ' ').title()}",
        labels={metric_name: metric_name.replace('_', ' ').title(), "model_name": "Model Registered Name"},
        color_discrete_map={
            "Base": "#94A3B8",
            "SFT": "#3B82F6",
            "LoRA": "#8B5CF6",
            "QLoRA": "#EC4899",
            "DPO": "#10B981"
        }
    )
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    
    return fig
