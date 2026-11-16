"""
View: Analytics Dashboard Page
Displays evaluation metrics (MAE, RMSE, R2), dataset statistics, and interactive Plotly charts.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from src.model_service import MODEL_METRICS
from src.data_service import (
    DATASET_OVERVIEW,
    load_actual_vs_predicted,
    load_sample_actual_vs_predicted,
    load_by_age_group,
    load_by_region,
    load_by_gender,
    load_by_contagion_type,
)

# Custom Plotly Healthcare Palette
THEME_NAVY = "#0F2537"
THEME_SLATE = "#1B3B5F"
THEME_TEAL = "#008080"
THEME_BRIGHT_TEAL = "#00A896"
THEME_BG = "#F8FAFC"
THEME_ACCENT_ORANGE = "#E65100"


def render_dashboard_page():
    st.markdown("""
    <div class="health-header" style="padding: 1.8rem 2.2rem; margin-bottom: 1.5rem;">
        <div class="badge-pill">Model Performance &bull; Epidemiological Insights</div>
        <h1 style="font-size: 1.85rem;">Clinical ML Evaluation & Dataset Analytics</h1>
        <p>Quantitative validation of the PySpark Random Forest Regressor and comprehensive cohort exploration across 275,148 confirmed COVID-19 cases.</p>
    </div>
    """, unsafe_allow_html=True)

    # 1. Top Metrics KPI Row
    st.markdown("### 📈 Model Evaluation Metrics (Test Set)")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.markdown(f"""
        <div class="stat-card" style="border-left-color: #00A896;">
            <div class="stat-label">Mean Absolute Error (MAE)</div>
            <div class="stat-value">{MODEL_METRICS['mae']:.4f} <span style="font-size: 1rem; color: #64748B;">days</span></div>
            <div class="stat-subtext">Baseline: {MODEL_METRICS['baseline_mae']:.4f} d (-0.14 d)</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="stat-card" style="border-left-color: #028090;">
            <div class="stat-label">Root Mean Sq Error (RMSE)</div>
            <div class="stat-value">{MODEL_METRICS['rmse']:.4f} <span style="font-size: 1rem; color: #64748B;">days</span></div>
            <div class="stat-subtext">Baseline: {MODEL_METRICS['baseline_rmse']:.4f} d (-0.87 d)</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="stat-card" style="border-left-color: #1B3B5F;">
            <div class="stat-label">R-Squared (R&sup2;)</div>
            <div class="stat-value">{MODEL_METRICS['r2']:.4f}</div>
            <div class="stat-subtext">Explained Variance Ratio</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="stat-card" style="border-left-color: #0F2537;">
            <div class="stat-label">Evaluated Test Patients</div>
            <div class="stat-value">{DATASET_OVERVIEW['test_records']:,}</div>
            <div class="stat-subtext">20% Holdout Split (seed 42)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Dataset Overview Stats Table / Summary
    with st.expander("🔍 Dataset & Preprocessing Pipeline Summary", expanded=False):
        dcol1, dcol2, dcol3 = st.columns(3)
        with dcol1:
            st.metric("Total Cohort Size", f"{DATASET_OVERVIEW['total_records']:,} patients")
            st.metric("Target Variable", DATASET_OVERVIEW['target_column'])
        with dcol2:
            st.metric("Training Subset (80%)", f"{DATASET_OVERVIEW['train_records']:,} patients")
            st.metric("Target Mean &plusmn; Std", f"{DATASET_OVERVIEW['target_mean']} &plusmn; {DATASET_OVERVIEW['target_std']} days")
        with dcol3:
            st.metric("Testing Subset (20%)", f"{DATASET_OVERVIEW['test_records']:,} patients")
            st.metric("Target Range Truncated", f"{DATASET_OVERVIEW['target_min']:.0f} to {DATASET_OVERVIEW['target_max']:.0f} days")

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Chart Section 1: Actual vs Predicted Recovery Days
    st.markdown("### 🎯 Model Accuracy: Actual vs. Predicted Days")
    df_actual_vs_pred = load_actual_vs_predicted()

    if not df_actual_vs_pred.empty:
        fig1 = go.Figure()
        # Ideal line
        fig1.add_trace(go.Scatter(
            x=df_actual_vs_pred["actual_days"],
            y=df_actual_vs_pred["actual_days"],
            mode="lines",
            name="Ideal Perfect Prediction (y = x)",
            line=dict(color="#94A3B8", dash="dash", width=2)
        ))
        # Average Model Prediction
        fig1.add_trace(go.Scatter(
            x=df_actual_vs_pred["actual_days"],
            y=df_actual_vs_pred["avg_predicted"],
            mode="lines+markers",
            name="Random Forest Average Prediction",
            line=dict(color=THEME_BRIGHT_TEAL, width=3),
            marker=dict(size=6, color=THEME_SLATE)
        ))
        # Patient volume bar
        fig1.add_trace(go.Bar(
            x=df_actual_vs_pred["actual_days"],
            y=df_actual_vs_pred["patients"],
            name="Patient Count (Histogram)",
            yaxis="y2",
            opacity=0.18,
            marker_color=THEME_SLATE
        ))

        fig1.update_layout(
            title="Actual Days to Recovery vs. Average Predicted Days (with Patient Volume)",
            xaxis_title="Actual Recovery Days (Diagnosis to Negative / Discharge)",
            yaxis=dict(title="Predicted Recovery Days (Model Output)", side="left"),
            yaxis2=dict(
                title="Number of Patients",
                side="right",
                overlaying="y",
                showgrid=False
            ),
            plot_bgcolor=THEME_BG,
            paper_bgcolor="#FFFFFF",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=60, b=40),
            height=460,
        )
        st.plotly_chart(fig1, use_container_width=True)

    # 4. Chart Section 2: Sample Scatter & Residual Distribution
    c_scatter, c_age = st.columns([1, 1])

    with c_scatter:
        df_sample = load_sample_actual_vs_predicted()
        if not df_sample.empty:
            fig_sample = px.scatter(
                df_sample,
                x="actual",
                y="predicted",
                color="abs_error",
                color_continuous_scale="Tealgrn",
                labels={"actual": "Actual Days", "predicted": "Predicted Days", "abs_error": "Absolute Error (d)"},
                title="1,000 Patient Test Sample: Prediction Scatter",
                opacity=0.75
            )
            # Add identity line
            fig_sample.add_shape(
                type="line", line=dict(dash="dash", color="#94A3B8"),
                x0=0, x1=55, y0=0, y1=55
            )
            fig_sample.update_layout(
                plot_bgcolor=THEME_BG,
                paper_bgcolor="#FFFFFF",
                height=380,
                margin=dict(l=20, r=20, t=50, b=30)
            )
            st.plotly_chart(fig_sample, use_container_width=True)

    with c_age:
        df_age = load_by_age_group()
        if not df_age.empty:
            fig_age = go.Figure()
            fig_age.add_trace(go.Bar(
                x=df_age["age_group"],
                y=df_age["avg_recovery_days"],
                name="Avg Recovery Days",
                marker_color=THEME_BRIGHT_TEAL,
                text=df_age["avg_recovery_days"].round(2),
                textposition="auto"
            ))
            fig_age.update_layout(
                title="Average Recovery Days by Age Cohort",
                xaxis_title="Age Group (years)",
                yaxis_title="Average Days to Recovery",
                yaxis=dict(range=[8, 15]),
                plot_bgcolor=THEME_BG,
                paper_bgcolor="#FFFFFF",
                height=380,
                margin=dict(l=20, r=20, t=50, b=30)
            )
            st.plotly_chart(fig_age, use_container_width=True)

    # 5. Chart Section 3: Geographic & Transmission Analysis
    c_geo, c_trans = st.columns([1.1, 0.9])

    with c_geo:
        df_reg = load_by_region()
        if not df_reg.empty:
            fig_reg = px.bar(
                df_reg.sort_values("patients", ascending=True),
                x="patients",
                y="region",
                orientation="h",
                color="avg_recovery_days",
                color_continuous_scale="Blues",
                labels={"patients": "Patient Count", "region": "Department", "avg_recovery_days": "Avg Days"},
                title="Top 10 Colombian Departments by Patient Volume & Recovery Time",
            )
            fig_reg.update_layout(
                plot_bgcolor=THEME_BG,
                paper_bgcolor="#FFFFFF",
                height=400,
                margin=dict(l=20, r=20, t=50, b=30)
            )
            st.plotly_chart(fig_reg, use_container_width=True)

    with c_trans:
        df_contagion = load_by_contagion_type()
        df_gender = load_by_gender()
        
        tab_trans, tab_gender = st.tabs(["Transmission Mode", "Gender Distribution"])
        with tab_trans:
            if not df_contagion.empty:
                fig_trans = px.pie(
                    df_contagion,
                    names="transmission_label",
                    values="patients",
                    color_discrete_sequence=[THEME_NAVY, THEME_BRIGHT_TEAL, THEME_ACCENT_ORANGE],
                    hole=0.45,
                    title="Cases by Mode of Transmission"
                )
                fig_trans.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_trans, use_container_width=True)
                
        with tab_gender:
            if not df_gender.empty:
                fig_gen = px.bar(
                    df_gender,
                    x="gender_name",
                    y="avg_recovery_days",
                    color="gender_name",
                    color_discrete_sequence=[THEME_TEAL, THEME_SLATE],
                    title="Average Recovery Days by Gender",
                    text=df_gender["avg_recovery_days"].round(2)
                )
                fig_gen.update_layout(
                    height=340,
                    yaxis=dict(range=[10, 14]),
                    margin=dict(l=10, r=10, t=40, b=10),
                    showlegend=False
                )
                st.plotly_chart(fig_gen, use_container_width=True)
