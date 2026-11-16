"""
View: Home Page
Project Introduction, Healthcare Architecture, and Workflow Explanation.
"""

import streamlit as st


def render_home_page():
    # Hero Header Banner
    st.markdown("""
    <div class="health-header">
        <div class="badge-pill">Apache Spark MLlib &bull; Random Forest Regression</div>
        <h1>COVID-19 Recovery Time Prediction Engine</h1>
        <p>A high-performance distributed machine learning platform designed to estimate patient recovery durations using epidemiological, clinical, and demographic features from the Colombian National Health Institute (INS) registry.</p>
    </div>
    """, unsafe_allow_html=True)

    # Key Architecture Highlights
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Model Architecture</div>
            <div class="stat-value">30 Trees</div>
            <div class="stat-subtext">Max Depth 8 &bull; Spark MLlib</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Training Records</div>
            <div class="stat-value">275k+</div>
            <div class="stat-subtext">Confirmed Recovered Cases</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Model Accuracy</div>
            <div class="stat-value">4.74 d</div>
            <div class="stat-subtext">MAE (Mean Absolute Error)</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Pipeline Features</div>
            <div class="stat-value">58 Dim</div>
            <div class="stat-subtext">8 Raw &bull; Scaled Vector</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How the Prediction System Works
    st.markdown("""
    <div class="health-card">
        <div class="health-card-title">
            <span>🔬</span> How the Prediction System Works
        </div>
        <p style="color: #475569; font-size: 0.95rem; line-height: 1.6; margin-bottom: 1.5rem;">
            The recovery time prediction engine processes individual patient attributes through an end-to-end Apache Spark distributed machine learning pipeline. Every step—from categorical encoding to decision tree voting—is executed deterministically by the trained model pipeline.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="step-box">
            <div class="step-number">1</div>
            <div class="step-title">Patient Profile Input</div>
            <div class="step-desc">
                Clinical timing (symptom onset to diagnosis delay) and demographics (age, gender, geographical department, transmission origin, ethnicity, care location, and clinical severity).
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="step-box">
            <div class="step-number">2</div>
            <div class="step-title">Distributed Preprocessing</div>
            <div class="step-desc">
                Missing values are imputed using population medians (37 years; 8 days delay). Categorical fields pass through 6 StringIndexers with unknown token handling and One-Hot Encoding.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="step-box">
            <div class="step-number">3</div>
            <div class="step-title">Vector Normalization</div>
            <div class="step-desc">
                VectorAssembler joins the imputed numeric features with categorical indicator vectors into a 58-dimensional sparse representation, normalized via StandardScaler.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="step-box">
            <div class="step-number">4</div>
            <div class="step-title">Random Forest Inference</div>
            <div class="step-desc">
                An ensemble of 30 independent regression decision trees evaluates the normalized vector in parallel. The collective leaf predictions are averaged into the estimated days to recovery.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Core Features & Platform Value
    col_left, col_right = st.columns([1.1, 0.9])
    with col_left:
        st.markdown("""
        <div class="health-card">
            <div class="health-card-title">
                <span>🎯</span> Clinical & Research Objectives
            </div>
            <ul style="color: #475569; font-size: 0.92rem; line-height: 1.8; padding-left: 1.2rem; margin: 0;">
                <li><strong>Resource Planning:</strong> Assist healthcare administrators in forecasting bed turnover and home-isolation monitoring windows.</li>
                <li><strong>Prognosis Guidance:</strong> Provide personalized recovery duration horizons based on empirical epidemiological patterns.</li>
                <li><strong>Empirical Rigor:</strong> Trained on over 275,000 real-world patient records with an 80/20 train-test split, outperforming baseline average estimation by 0.87 days RMSE.</li>
                <li><strong>Production Integration:</strong> Seamlessly serves fitted Spark PipelineModel artifacts in a responsive, low-latency web application.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div class="health-card">
            <div class="health-card-title">
                <span>🚀</span> Ready to Predict?
            </div>
            <p style="color: #475569; font-size: 0.92rem; line-height: 1.6; margin-bottom: 1.2rem;">
                Navigate to the <strong>Recovery Prediction</strong> page to input specific patient attributes into the fitted model and compute the expected days to recovery.
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("👉 Proceed to Prediction Page", type="primary", use_container_width=True):
            st.session_state["nav_selection"] = "🔮 Recovery Prediction"
            st.rerun()

    # Mandatory Educational / Research Disclaimer
    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ IMPORTANT MEDICAL & EDUCATIONAL DISCLAIMER:</strong><br>
        This software application and machine learning model are developed strictly for <strong>educational, academic, and research demonstration purposes</strong> as part of the INT315 Machine Learning Project. It does <strong>not</strong> constitute medical advice, clinical diagnosis, or patient management guidance. Recovery times depend heavily on uncaptured individual variables (e.g., vaccination status, specific viral variants, underlying comorbidities, oxygen saturation, and individual immune responses). Always consult licensed healthcare professionals for medical decisions.
    </div>
    """, unsafe_allow_html=True)
