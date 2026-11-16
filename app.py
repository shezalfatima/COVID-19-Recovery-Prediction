"""
Main Streamlit Application
Title: COVID-19 Recovery Time Prediction using Apache Spark and Random Forest Regression
Course: INT315 Machine Learning Project
"""

import streamlit as st
import os
import sys

# Page Configuration
st.set_page_config(
    page_title="COVID-19 Recovery Predictor | Apache Spark MLlib",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Healthcare CSS
from src.styles import CUSTOM_CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Import Services and Views
from src.model_service import is_model_ready, get_load_error, MODEL_METRICS
from views.home import render_home_page
from views.prediction import render_prediction_page
from views.dashboard import render_dashboard_page
from views.about import render_about_page

# Session State Initialization for Navigation
if "nav_selection" not in st.session_state:
    st.session_state["nav_selection"] = "🏠 Home"

# Sidebar Branding & Navigation
with st.sidebar:
    st.markdown("""
    <div style="text-align: left; padding: 0.5rem 0 1rem 0;">
        <div style="font-size: 1.6rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
            🩺 COVID-19
        </div>
        <div style="font-size: 0.95rem; font-weight: 600; color: #00A896; margin-top: -0.2rem;">
            Recovery Prediction Engine
        </div>
        <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.2rem;">
            Apache Spark 4.2.0 &bull; Random Forest
        </div>
    </div>
    <hr style="border: 0; border-top: 1px solid rgba(255, 255, 255, 0.12); margin: 0.5rem 0 1.2rem 0;">
    """, unsafe_allow_html=True)

    nav_options = [
        "🏠 Home",
        "🔮 Recovery Prediction",
        "📊 Analytics Dashboard",
        "ℹ️ About the Model"
    ]
    
    # Sync with session state if button was clicked on another page
    current_idx = 0
    if st.session_state["nav_selection"] in nav_options:
        current_idx = nav_options.index(st.session_state["nav_selection"])

    selected_page = st.radio(
        "Navigation",
        options=nav_options,
        index=current_idx,
        label_visibility="collapsed"
    )
    st.session_state["nav_selection"] = selected_page

    st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255, 255, 255, 0.12); margin: 1.5rem 0 1rem 0;'>", unsafe_allow_html=True)

    # Sidebar Engine & Model Status Card
    model_ok = is_model_ready()
    status_color = "#10B981" if model_ok else "#EF4444"
    status_label = "Engine Online & Ready" if model_ok else "Engine Initialization Error"

    st.markdown(f"""
    <div style="background: rgba(255,255,255,0.06); padding: 0.9rem; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1); margin-bottom: 1rem;">
        <div style="font-size: 0.75rem; text-transform: uppercase; color: #94A3B8; font-weight: 600; margin-bottom: 0.4rem;">
            Engine Health
        </div>
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="display: inline-block; width: 9px; height: 9px; border-radius: 50%; background-color: {status_color};"></span>
            <span style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9;">{status_label}</span>
        </div>
        <div style="font-size: 0.75rem; color: #CBD5E1; margin-top: 0.4rem;">
            PySpark MLlib &bull; 30 Trees
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Quick Specs
    st.markdown(f"""
    <div style="background: rgba(255,255,255,0.04); padding: 0.9rem; border-radius: 10px; border: 1px solid rgba(255,255,255,0.08); font-size: 0.8rem; color: #CBD5E1; line-height: 1.6;">
        <div><strong>Algorithm:</strong> Random Forest</div>
        <div><strong>MAE:</strong> {MODEL_METRICS['mae']:.4f} days</div>
        <div><strong>RMSE:</strong> {MODEL_METRICS['rmse']:.4f} days</div>
        <div><strong>R&sup2;:</strong> {MODEL_METRICS['r2']:.4f}</div>
        <div><strong>Records:</strong> 275,148</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("INT315 Course Project &bull; Educational Research Use Only")

# Page Routing
if selected_page == "🏠 Home":
    render_home_page()
elif selected_page == "🔮 Recovery Prediction":
    render_prediction_page()
elif selected_page == "📊 Analytics Dashboard":
    render_dashboard_page()
elif selected_page == "ℹ️ About the Model":
    render_about_page()
