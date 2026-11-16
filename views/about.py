"""
View: About Model Page
In-depth technical explanation of Random Forest Regression, the Spark MLlib training process, and clinical limitations.
"""

import streamlit as st
from src.model_service import MODEL_METRICS


def render_about_page():
    st.markdown("""
    <div class="health-header" style="padding: 1.8rem 2.2rem; margin-bottom: 1.5rem;">
        <div class="badge-pill">Methodology &bull; Technical Architecture</div>
        <h1 style="font-size: 1.85rem;">About the PySpark Random Forest Model</h1>
        <p>Comprehensive algorithmic foundations, distributed pipeline architecture, evaluation methodology, and clinical limitations.</p>
    </div>
    """, unsafe_allow_html=True)

    # 1. Random Forest Regression Section
    st.markdown("""
    <div class="health-card">
        <div class="health-card-title">
            <span>🌲</span> Algorithmic Foundation: Random Forest Regression
        </div>
        <p style="color: #334155; font-size: 0.95rem; line-height: 1.6;">
            <strong>Random Forest Regressor</strong> is an ensemble machine learning algorithm that constructs a multitude of decorrelated decision trees during training and outputs the mean prediction of the individual trees:
        </p>
        <div style="background: #F1F5F9; padding: 0.8rem 1.2rem; border-radius: 8px; font-family: monospace; font-size: 1rem; color: #0F2537; margin: 0.8rem 0;">
            &fnof;(x) = (1 / B) &times; &sum;<sub>b=1</sub><sup>B</sup> T<sub>b</sub>(x)
        </div>
        <p style="color: #475569; font-size: 0.92rem; line-height: 1.6; margin: 0;">
            Where <em>B = 30</em> represents the ensemble size (number of trees), and <em>T<sub>b</sub>(x)</em> represents the prediction of the <em>b</em>-th individual regression tree grown to a maximum depth of 8.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c_rf1, c_rf2, c_rf3 = st.columns(3)
    with c_rf1:
        st.markdown("""
        <div class="step-box" style="border-top-color: #00A896;">
            <div class="step-title">1. Bootstrap Aggregating (Bagging)</div>
            <div class="step-desc">
                Each tree is fitted on a bootstrap sample drawn with replacement from the 220,118 training records, reducing overall model variance without inflating bias.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c_rf2:
        st.markdown("""
        <div class="step-box" style="border-top-color: #028090;">
            <div class="step-title">2. Random Feature Subspace</div>
            <div class="step-desc">
                At each node split, only a randomized subset of the 58 scaled features is considered, decorrelating individual trees and preventing single dominant features from masking subtle clinical interactions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c_rf3:
        st.markdown("""
        <div class="step-box" style="border-top-color: #0F2537;">
            <div class="step-title">3. Depth & Regularization</div>
            <div class="step-desc">
                Constraining maximum depth to 8 prevents trees from memorizing demographic outliers or noisy administrative delays, preserving generalizability across unseen patient cohorts.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Apache Spark MLlib Distributed Training Pipeline
    st.markdown("""
    <div class="health-card">
        <div class="health-card-title">
            <span>⚙️</span> Apache Spark 4.2.0 Preprocessing & Training Pipeline
        </div>
        <p style="color: #334155; font-size: 0.95rem; line-height: 1.6;">
            The model was trained on distributed Apache Spark 4.2.0 leveraging MLlib's high-level <code>Pipeline</code> abstraction. The fitted pipeline encapsulates all feature transformations and estimators in an immutable 11-stage sequence:
        </p>
        <ol style="color: #475569; font-size: 0.92rem; line-height: 1.8; padding-left: 1.5rem;">
            <li><strong>Imputer (Median):</strong> Computes and fills missing numerical values (median age = 37.0 years; median diagnosis delay = 8.0 days).</li>
            <li><strong>StringIndexer (Stages 1&ndash;6):</strong> Encodes the 6 categorical variables (<code>gender</code>, <code>region</code>, <code>contagion_type</code>, <code>ethnic_group</code>, <code>care_location</code>, <code>severity</code>) into ordered integer indices, configured with <code>handleInvalid="keep"</code> to accommodate previously unobserved categories safely.</li>
            <li><strong>OneHotEncoder:</strong> Maps indexed categorical variables into binary sparse vectors with <code>dropLast=True</code>.</li>
            <li><strong>VectorAssembler:</strong> Concatenates imputed numeric features and one-hot vectors into a single 58-dimensional feature vector.</li>
            <li><strong>StandardScaler:</strong> Standardizes feature scale (<code>withMean=False, withStd=True</code>) to stabilize tree split evaluations across varied magnitudes.</li>
            <li><strong>RandomForestRegressor:</strong> Fits 30 decision trees with <code>maxDepth=8, seed=42</code> minimizing variance impurity.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    # 3. Model Performance Comparison Table
    st.markdown("### 📊 Performance Summary: Model vs. Baseline")
    col_t1, col_t2 = st.columns([1.2, 0.8])
    with col_t1:
        st.markdown(f"""
        | Metric | Random Forest (Spark MLlib) | Mean Baseline | Improvement |
        | :--- | :--- | :--- | :--- |
        | **Mean Absolute Error (MAE)** | **{MODEL_METRICS['mae']:.4f} days** | {MODEL_METRICS['baseline_mae']:.4f} days | -0.1401 days (-2.9%) |
        | **Root Mean Squared Error (RMSE)** | **{MODEL_METRICS['rmse']:.4f} days** | {MODEL_METRICS['baseline_rmse']:.4f} days | -0.8710 days (-11.3%) |
        | **Coefficient of Determination (R&sup2;)** | **{MODEL_METRICS['r2']:.4f}** | 0.0000 | +0.2136 |
        | **Training Rows** | 220,118 (80%) | 220,118 | &mdash; |
        | **Test Rows** | 55,030 (20%) | 55,030 | &mdash; |
        """)

    with col_t2:
        st.markdown("""
        <div class="health-card" style="height: 100%; border-left: 4px solid #008080;">
            <div class="health-card-title" style="font-size: 1rem;">
                <span>💡</span> Clinical Interpretation of Metrics
            </div>
            <p style="color: #475569; font-size: 0.88rem; line-height: 1.5; margin: 0;">
                The Random Forest reduces RMSE by <strong>0.87 days</strong> compared to naive baseline average prediction, demonstrating that epidemiological factors carry genuine predictive signal. An MAE of <strong>4.74 days</strong> means that, on average, individual recovery forecasts are accurate within approximately four and a half days of true clinical viral clearance.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Clinical Context & Limitations
    st.markdown("""
    <div class="health-card">
        <div class="health-card-title">
            <span>⚠️</span> Limitations & Epidemiological Context
        </div>
        <ul style="color: #475569; font-size: 0.92rem; line-height: 1.7; padding-left: 1.2rem; margin: 0;">
            <li><strong>Biological Unobservables (R&sup2; = 0.2136):</strong> COVID-19 viral shedding and immunological clearance are dominated by biological parameters not captured in standard public health surveillance registries—such as initial viral inoculum, specific SARS-CoV-2 lineage (e.g., Delta vs. Omicron), neutralizing antibody titers, cellular immunity, and specific chronic comorbidities (diabetes, chronic obstructive pulmonary disease, hypertension).</li>
            <li><strong>Cohort Homogeneity:</strong> Over 99% of recovered patients in this filtered cohort had mild disease managed in home isolation (<em>casa / leve</em>). Consequently, the model is calibrated for uncomplicated outpatient trajectories and is not designed for critical ICU patients.</li>
            <li><strong>Target Truncation:</strong> Recovery durations were filtered during preprocessing to 1&ndash;60 days to remove administrative artifacts (e.g. data backlog closures) and clerical anomalies.</li>
            <li><strong>Reporting Latency:</strong> Dates of recovery in public health records often reflect PCR re-testing schedules or administrative follow-up calls rather than exact physiological symptom cessation.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Educational & Academic Notice
    st.markdown("""
    <div class="disclaimer-box">
        <strong>Academic Project Notice:</strong> This web application and machine learning pipeline are part of the INT315 Machine Learning Course Project. They serve as an educational showcase of distributed big data processing with Apache Spark 4.2.0, MLlib pipeline engineering, and responsive Streamlit deployment. This is not a clinical medical device.
    </div>
    """, unsafe_allow_html=True)
