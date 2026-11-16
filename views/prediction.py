"""
View: Prediction Page
Form for all eight model input features and real-time PySpark PipelineModel inference.
"""

import streamlit as st
import time
from src.model_service import (
    predict_recovery_time,
    is_model_ready,
    get_load_error,
    CATEGORICAL_OPTIONS,
    MODEL_METRICS,
)


def render_prediction_page():
    st.markdown("""
    <div class="health-header" style="padding: 1.8rem 2.2rem; margin-bottom: 1.5rem;">
        <div class="badge-pill">Inference Interface</div>
        <h1 style="font-size: 1.85rem;">COVID-19 Recovery Time Estimator</h1>
        <p>Enter patient clinical and demographic parameters to evaluate estimated recovery duration using the fitted Apache Spark Random Forest model.</p>
    </div>
    """, unsafe_allow_html=True)

    # Check model availability first
    model_ready = is_model_ready()
    load_error = get_load_error()

    if not model_ready:
        st.error(f"""
        **🚨 Real PySpark PipelineModel Unavailable**
        
        The application cannot load the trained Apache Spark Random Forest model:
        `{load_error}`
        
        *As mandated by project constraints, predictions will not be simulated or hardcoded.*
        Please verify that the model directory `data/random_forest_model` exists and Java / PySpark are properly configured.
        """)
        return

    # Status pill indicator
    st.markdown(f"""
    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.25rem;">
        <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; background-color: #10B981;"></span>
        <span style="font-size: 0.88rem; font-weight: 600; color: #065F46; background: #D1FAE5; padding: 0.2rem 0.75rem; border-radius: 9999px;">
            PySpark PipelineModel Loaded &bull; 30 Decision Trees &bull; 58 Features
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Form with two columns for the 8 features
    with st.form(key="prediction_form"):
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("##### 🩺 Clinical & Temporal Features")
            
            # 1. age_years
            age_years = st.number_input(
                "Patient Age (years)",
                min_value=0.0,
                max_value=120.0,
                value=37.0,
                step=1.0,
                help="Patient's age in full years. (Dataset median: 37 years)"
            )
            
            # 2. symptom_to_diagnosis_days
            symptom_to_diagnosis_days = st.number_input(
                "Symptom to Diagnosis Delay (days)",
                min_value=0.0,
                max_value=60.0,
                value=4.0,
                step=1.0,
                help="Days elapsed between initial symptom onset and clinical laboratory confirmation. (Dataset median: 8 days)"
            )
            
            # 3. gender
            gender_options = [code for code, _ in CATEGORICAL_OPTIONS["gender"]]
            gender_labels = {code: label for code, label in CATEGORICAL_OPTIONS["gender"]}
            selected_gender = st.selectbox(
                "Biological Gender",
                options=gender_options,
                format_func=lambda x: gender_labels[x],
                help="Patient biological gender registered in clinical records."
            )
            
            # 4. severity
            severity_options = [code for code, _ in CATEGORICAL_OPTIONS["severity"]]
            severity_labels = {code: label for code, label in CATEGORICAL_OPTIONS["severity"]}
            selected_severity = st.selectbox(
                "Initial Clinical Severity",
                options=severity_options,
                format_func=lambda x: severity_labels[x],
                help="Initial symptom severity level diagnosed at triage."
            )

        with col_right:
            st.markdown("##### 📍 Geographic & Epidemiological Profile")
            
            # 5. region
            region_options = [code for code, _ in CATEGORICAL_OPTIONS["region"]]
            region_labels = {code: label for code, label in CATEGORICAL_OPTIONS["region"]}
            selected_region = st.selectbox(
                "Geographic Region / Department (Colombia)",
                options=region_options,
                format_func=lambda x: region_labels[x],
                index=0,  # Default: BOGOTA
                help="Department or district of case registration in Colombia."
            )
            
            # 6. contagion_type
            contagion_options = [code for code, _ in CATEGORICAL_OPTIONS["contagion_type"]]
            contagion_labels = {code: label for code, label in CATEGORICAL_OPTIONS["contagion_type"]}
            selected_contagion = st.selectbox(
                "Mode of Transmission (Contagion Source)",
                options=contagion_options,
                format_func=lambda x: contagion_labels[x],
                help="Epidemiological classification of how the patient acquired the virus."
            )
            
            # 7. ethnic_group
            ethnic_options = [code for code, _ in CATEGORICAL_OPTIONS["ethnic_group"]]
            ethnic_labels = {code: label for code, label in CATEGORICAL_OPTIONS["ethnic_group"]}
            selected_ethnic = st.selectbox(
                "Ethnic Group Classification",
                options=ethnic_options,
                format_func=lambda x: ethnic_labels[x],
                index=0,  # Code 6 (General Population) is majority
                help="Official ethnic demographic classification code defined by INS Colombia."
            )
            
            # 8. care_location
            care_options = [code for code, _ in CATEGORICAL_OPTIONS["care_location"]]
            care_labels = {code: label for code, label in CATEGORICAL_OPTIONS["care_location"]}
            selected_care = st.selectbox(
                "Care Location / Management Setting",
                options=care_options,
                format_func=lambda x: care_labels[x],
                help="Primary care delivery setting (e.g. Home isolation vs. healthcare facility)."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button(
            "⚡ Predict Recovery Time",
            type="primary",
            use_container_width=True
        )

    # Process prediction upon submission
    if submit_btn:
        payload = {
            "age_years": age_years,
            "symptom_to_diagnosis_days": symptom_to_diagnosis_days,
            "gender": selected_gender,
            "region": selected_region,
            "contagion_type": selected_contagion,
            "ethnic_group": selected_ethnic,
            "care_location": selected_care,
            "severity": selected_severity,
        }

        with st.spinner("Executing PySpark Pipeline (Imputer ➔ StringIndexers ➔ OHE ➔ Assembler ➔ Scaler ➔ Random Forest)..."):
            start_time = time.time()
            try:
                result = predict_recovery_time(payload)
                elapsed = time.time() - start_time
            except Exception as e:
                st.error(f"Prediction execution failed: {str(e)}")
                return

        # Display Hero Result Card
        pred_days = result["prediction_days"]
        low_bound = result["lower_bound"]
        high_bound = result["upper_bound"]
        mae = result["mae"]
        tier = result["tier"]
        tier_color = result["tier_color"]
        tier_desc = result["tier_desc"]

        st.markdown(f"""
        <div class="prediction-hero">
            <div class="prediction-hero-label">Estimated Viral Clearance &bull; Model Prediction</div>
            <div class="prediction-hero-value">
                {pred_days} <span class="prediction-hero-unit">Days</span>
            </div>
            <div class="prediction-hero-interval">
                Expected Clinical Horizon: <strong>{low_bound} &ndash; {high_bound} Days</strong> (&plusmn;{mae:.1f} d MAE)
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Result Details & Clinical Breakdown
        col_res1, col_res2 = st.columns([1, 1])

        with col_res1:
            st.markdown(f"""
            <div class="health-card" style="border-left: 4px solid {tier_color};">
                <div class="health-card-title">
                    <span>📋</span> Prognostic Classification
                </div>
                <div style="font-size: 1.25rem; font-weight: 700; color: {tier_color}; margin-bottom: 0.5rem;">
                    {tier}
                </div>
                <p style="color: #475569; font-size: 0.92rem; line-height: 1.5; margin-bottom: 0.8rem;">
                    {tier_desc}
                </p>
                <div style="font-size: 0.82rem; color: #64748B;">
                    Inference calculated via Apache Spark in <strong>{elapsed:.2f} seconds</strong> across 30 decision trees.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            st.markdown("""
            <div class="health-card">
                <div class="health-card-title">
                    <span>🔬</span> Patient Vector Summary
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; font-size: 0.88rem; color: #334155;">
            """, unsafe_allow_html=True)
            
            profile_html = "".join([
                f"<div><strong>{k}:</strong> {v}</div>"
                for k, v in result["patient_profile"].items()
            ])
            st.markdown(f"""
                {profile_html}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Educational Disclaimer Box
    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ Clinical Notice:</strong> Predicted recovery duration is an empirical statistical estimate derived from historical population health data in Colombia. It should not be used as an absolute medical threshold. Individual recovery trajectories may vary based on clinical management and personalized patient factors.
    </div>
    """, unsafe_allow_html=True)
