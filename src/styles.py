"""
Healthcare Dashboard Theme & CSS Styles
Color Palette:
- Deep Navy: #0F2537
- Primary Slate/Navy: #1B3B5F
- Medical Teal: #008080
- Bright Teal Accent: #00A896
- Light Background: #F8FAFC
- Card Surface: #FFFFFF
- Border Tone: #E2E8F0
- Text Main: #0F172A
- Text Muted: #64748B
"""

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Top app header */
    .stApp {
        background-color: #F8FAFC;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Custom Header Banner */
    .health-header {
        background: linear-gradient(135deg, #0F2537 0%, #1B3B5F 55%, #008080 100%);
        color: white;
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 25px -5px rgba(15, 37, 55, 0.15), 0 8px 10px -6px rgba(15, 37, 55, 0.1);
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    .health-header h1 {
        color: #FFFFFF !important;
        font-weight: 700;
        font-size: 2.1rem;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.02em;
    }

    .health-header p {
        color: #E2E8F0;
        font-size: 1.05rem;
        margin: 0;
        line-height: 1.5;
    }

    .badge-pill {
        display: inline-flex;
        align-items: center;
        background: rgba(0, 168, 150, 0.2);
        border: 1px solid rgba(0, 168, 150, 0.4);
        color: #A7F3D0;
        padding: 0.3rem 0.8rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* Custom Cards */
    .health-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .health-card:hover {
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -4px rgba(0, 0, 0, 0.04);
    }

    .health-card-title {
        color: #0F2537;
        font-size: 1.15rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Metric Stat Card */
    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        text-align: left;
        position: relative;
        overflow: hidden;
        border-left: 4px solid #00A896;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }

    .stat-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }

    .stat-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F2537;
        line-height: 1.2;
    }

    .stat-subtext {
        font-size: 0.8rem;
        color: #008080;
        margin-top: 0.35rem;
        font-weight: 500;
    }

    /* Prediction Result Banner */
    .prediction-hero {
        background: linear-gradient(135deg, #0F2537 0%, #008080 100%);
        color: white;
        border-radius: 16px;
        padding: 2.2rem;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 12px 24px -6px rgba(0, 128, 128, 0.25);
    }

    .prediction-hero-label {
        font-size: 0.95rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #A7F3D0;
        font-weight: 600;
    }

    .prediction-hero-value {
        font-size: 3.8rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.1;
        margin: 0.6rem 0;
    }

    .prediction-hero-unit {
        font-size: 1.5rem;
        font-weight: 500;
        color: #E2E8F0;
    }

    .prediction-hero-interval {
        font-size: 1.05rem;
        color: #CBD5E1;
        background: rgba(255, 255, 255, 0.12);
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 9999px;
        margin-top: 0.6rem;
    }

    /* Disclaimer box */
    .disclaimer-box {
        background-color: #FEF3C7;
        border: 1px solid #FCD34D;
        border-left: 5px solid #D97706;
        color: #92400E;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        font-size: 0.88rem;
        line-height: 1.5;
        margin-top: 1.5rem;
    }

    .disclaimer-box strong {
        color: #78350F;
    }

    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #0F2537;
        color: #FFFFFF;
    }

    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #E2E8F0 !important;
    }

    section[data-testid="stSidebar"] .stRadio label {
        color: #F8FAFC !important;
        font-weight: 500;
    }

    /* Step flow item */
    .step-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem;
        height: 100%;
        border-top: 4px solid #1B3B5F;
    }

    .step-number {
        display: inline-flex;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        background-color: #00A896;
        color: white;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
        margin-bottom: 0.75rem;
    }

    .step-title {
        font-weight: 600;
        color: #0F2537;
        font-size: 1.05rem;
        margin-bottom: 0.4rem;
    }

    .step-desc {
        color: #64748B;
        font-size: 0.88rem;
        line-height: 1.45;
    }
</style>
"""
