"""
Data Service: Provides aggregated datasets and statistics for the Analytics Dashboard.
Loads precomputed analytics from data/dashboard or excel directories with caching.
"""

import os
import pandas as pd
from typing import Dict, Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATASET_OVERVIEW = {
    "total_records": 275148,
    "train_records": 220118,
    "test_records": 55030,
    "target_column": "days_to_recovery",
    "target_min": 1.0,
    "target_max": 60.0,
    "target_mean": 12.28,
    "target_median": 12.0,
    "target_std": 7.70,
    "source_dataset": "National Health Institute of Colombia (INS) - COVID-19 Registry",
}


def get_data_file_path(filename: str) -> str:
    """Finds CSV either in excel/ or data/dashboard/."""
    path_excel = os.path.join(PROJECT_ROOT, "excel", filename)
    if os.path.exists(path_excel):
        return path_excel
        
    path_dash = os.path.join(PROJECT_ROOT, "data", "dashboard", filename.replace(".csv", ""))
    if os.path.exists(path_dash):
        # find part-*.csv inside directory
        for f in os.listdir(path_dash):
            if f.endswith(".csv") and not f.startswith("."):
                return os.path.join(path_dash, f)
                
    return path_excel


def load_actual_vs_predicted() -> pd.DataFrame:
    """Loads actual recovery days vs average predicted recovery days."""
    path = get_data_file_path("actual_vs_predicted.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = df.sort_values("actual_days")
        return df
    return pd.DataFrame(columns=["actual_days", "avg_predicted", "patients"])


def load_sample_actual_vs_predicted() -> pd.DataFrame:
    """Loads a 1,000 patient test sample with individual predictions."""
    path = get_data_file_path("sample_actual_vs_predicted.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Rename or clean columns if needed
        if "days_to_recovery" in df.columns:
            df["actual"] = df["days_to_recovery"]
        elif "actual_days" in df.columns:
            df["actual"] = df["actual_days"]
            
        if "prediction" in df.columns:
            df["predicted"] = df["prediction"]
        elif "predicted_days" in df.columns:
            df["predicted"] = df["predicted_days"]
            
        df["residual"] = df["actual"] - df["predicted"]
        df["abs_error"] = df["residual"].abs()
        return df
    return pd.DataFrame(columns=["actual", "predicted", "residual", "abs_error"])


def load_by_age_group() -> pd.DataFrame:
    """Loads recovery statistics aggregated by age cohort."""
    path = get_data_file_path("by_age_group.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Ensure ordered age group
        order = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+"]
        df["order"] = df["age_group"].map(lambda x: order.index(x) if x in order else 99)
        return df.sort_values("order").drop(columns=["order"])
    return pd.DataFrame(columns=["age_group", "avg_recovery_days", "patients"])


def load_by_region() -> pd.DataFrame:
    """Loads recovery statistics for top 10 regions by patient volume."""
    path = get_data_file_path("by_region.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=["region", "avg_recovery_days", "patients"])


def load_by_gender() -> pd.DataFrame:
    """Loads recovery statistics by gender."""
    path = get_data_file_path("by_gender.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["gender_name"] = df["gender"].map({"f": "Female (f)", "m": "Male (m)"}).fillna(df["gender"])
        return df
    return pd.DataFrame(columns=["gender", "avg_recovery_days", "patients", "gender_name"])


def load_by_contagion_type() -> pd.DataFrame:
    """Loads recovery statistics by contagion type."""
    path = get_data_file_path("by_contagion_type.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        labels = {
            "comunitaria": "Community Transmission",
            "relacionado": "Known Case Contact",
            "importado": "Imported Case"
        }
        df["transmission_label"] = df["contagion_type"].map(labels).fillna(df["contagion_type"])
        return df
    return pd.DataFrame(columns=["contagion_type", "avg_recovery_days", "patients", "transmission_label"])
