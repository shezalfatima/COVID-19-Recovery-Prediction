"""
Model Service: PySpark PipelineModel Management and Inference
Reuses the exact Apache Spark 4.2.0 fitted PipelineModel from data/random_forest_model.
"""

import os
import sys
import logging
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger("covid_model_service")

# Setup Hadoop & Java paths for PySpark on Windows
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HADOOP_DIR = os.path.join(PROJECT_ROOT, ".hadoop")

if sys.platform == "win32":
    if os.path.exists(HADOOP_DIR):
        os.environ["HADOOP_HOME"] = HADOOP_DIR
        os.environ["PATH"] = os.path.join(HADOOP_DIR, "bin") + os.pathsep + os.environ.get("PATH", "")

    if not os.environ.get("JAVA_HOME") and os.path.exists(r"C:\Program Files\Java\jdk-23"):
        os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-23"

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

_spark_session = None
_pipeline_model = None
_load_error: Optional[str] = None
_model_metadata: Dict[str, Any] = {}

# Exact training evaluation metrics
MODEL_METRICS = {
    "algorithm": "Random Forest Regressor (Apache Spark MLlib)",
    "spark_version": "4.2.0",
    "num_trees": 30,
    "max_depth": 8,
    "train_test_split": "80% / 20%",
    "mae": 4.7413,
    "rmse": 6.8322,
    "r2": 0.2136,
    "baseline_mae": 4.8814,
    "baseline_rmse": 7.7032,
    "target_feature": "days_to_recovery",
    "feature_count": 58,
}

# StringIndexer learned categories from training data
CATEGORICAL_OPTIONS = {
    "gender": [
        ("f", "Female (f)"),
        ("m", "Male (m)")
    ],
    "region": [
        ("BOGOTA", "Bogotá D.C."),
        ("ANTIOQUIA", "Antioquia"),
        ("VALLE", "Valle del Cauca"),
        ("BARRANQUILLA", "Barranquilla D.E."),
        ("SANTANDER", "Santander"),
        ("CUNDINAMARCA", "Cundinamarca"),
        ("CARTAGENA", "Cartagena D.E."),
        ("TOLIMA", "Tolima"),
        ("ATLANTICO", "Atlántico"),
        ("NORTE SANTANDER", "Norte de Santander"),
        ("CALDAS", "Caldas"),
        ("NARIÑO", "Nariño"),
        ("RISARALDA", "Risaralda"),
        ("HUILA", "Huila"),
        ("META", "Meta"),
        ("CESAR", "Cesar"),
        ("BOYACA", "Boyacá"),
        ("CORDOBA", "Córdoba"),
        ("QUINDIO", "Quindío"),
        ("STA MARTA D.E.", "Santa Marta D.E."),
        ("CAUCA", "Cauca"),
        ("SUCRE", "Sucre"),
        ("GUAJIRA", "La Guajira"),
        ("CAQUETA", "Caquetá"),
        ("CASANARE", "Casanare"),
        ("BOLIVAR", "Bolívar"),
        ("MAGDALENA", "Magdalena"),
        ("PUTUMAYO", "Putumayo"),
        ("CHOCO", "Chocó"),
        ("AMAZONAS", "Amazonas"),
        ("ARAUCA", "Arauca"),
        ("SAN ANDRES", "San Andrés y Providencia"),
        ("GUAVIARE", "Guaviare"),
        ("VAUPES", "Vaupés"),
        ("GUAINIA", "Guainía"),
        ("VICHADA", "Vichada"),
    ],
    "contagion_type": [
        ("comunitaria", "Community Transmission (comunitaria)"),
        ("relacionado", "Secondary / Contact with Known Case (relacionado)"),
        ("importado", "Imported Infection (importado)")
    ],
    "ethnic_group": [
        ("6", "Other / No Ethnic Minority Reported (Code 6)"),
        ("5", "Afro-Colombian / Palenquero / Raizal (Code 5)"),
        ("1", "Indigenous Population (Code 1)"),
        ("3", "Rom / Gypsy (Code 3)"),
        ("2", "Raizal of San Andrés & Providencia (Code 2)")
    ],
    "care_location": [
        ("casa", "Home Isolation (casa)"),
        ("unknown", "Unknown / Clinical Facility (unknown)")
    ],
    "severity": [
        ("leve", "Mild Illness (leve)"),
        ("unknown", "Unknown / Asymptomatic (unknown)")
    ]
}


def get_spark_session():
    """Returns or creates the singleton SparkSession for local execution."""
    global _spark_session
    if _spark_session is None:
        try:
            from pyspark.sql import SparkSession
            
            warehouse_path = os.path.join(PROJECT_ROOT, ".tmp", "spark_warehouse").replace("\\", "/")
            os.makedirs(os.path.join(PROJECT_ROOT, ".tmp", "spark_warehouse"), exist_ok=True)
            
            spark_mem = "768m" if sys.platform != "win32" else "1g"
            spark_master = "local[1]" if sys.platform != "win32" else "local[2]"
            
            _spark_session = (
                SparkSession.builder
                .master(spark_master)
                .appName("COVID19_Streamlit_Service")
                .config("spark.driver.memory", spark_mem)
                .config("spark.driver.bindAddress", "127.0.0.1")
                .config("spark.driver.host", "127.0.0.1")
                .config("spark.sql.warehouse.dir", warehouse_path)
                .config("spark.ui.enabled", "false")
                .getOrCreate()
            )
            _spark_session.sparkContext.setLogLevel("ERROR")
        except Exception as e:
            logger.error(f"Failed to start Spark session: {e}", exc_info=True)
            raise RuntimeError(f"Unable to initialize Apache Spark session: {e}")
    return _spark_session


def load_pipeline_model():
    """Loads the fitted PySpark PipelineModel from data/random_forest_model."""
    global _pipeline_model, _load_error, _model_metadata
    if _pipeline_model is not None:
        return _pipeline_model
    
    model_dir = os.path.join(PROJECT_ROOT, "data", "random_forest_model")
    if not os.path.exists(model_dir):
        _load_error = f"Model directory not found at {model_dir}"
        logger.error(_load_error)
        return None
    
    try:
        from pyspark.ml import PipelineModel
        spark = get_spark_session()
        formatted_path = os.path.abspath(model_dir).replace("\\", "/")
        _pipeline_model = PipelineModel.load(formatted_path)
        _model_metadata = {
            "path": formatted_path,
            "stages_count": len(_pipeline_model.stages),
            "stages": [s.__class__.__name__ for s in _pipeline_model.stages]
        }
        _load_error = None
        return _pipeline_model
    except Exception as e:
        _load_error = f"Error loading PySpark PipelineModel: {str(e)}"
        logger.error(_load_error, exc_info=True)
        _pipeline_model = None
        return None


def is_model_ready() -> bool:
    """Checks whether the PySpark model is successfully loaded and ready."""
    model = load_pipeline_model()
    return model is not None and _load_error is None


def get_load_error() -> Optional[str]:
    """Returns the model loading error message, if any."""
    return _load_error


def get_model_metadata() -> Dict[str, Any]:
    """Returns metadata about the loaded pipeline stages."""
    return _model_metadata


def validate_input(input_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validates the 8 required input features."""
    required_features = [
        "age_years", "symptom_to_diagnosis_days", "gender", "region",
        "contagion_type", "ethnic_group", "care_location", "severity"
    ]
    
    for f in required_features:
        if f not in input_data:
            return False, f"Missing required feature: {f}"
        if input_data[f] is None:
            return False, f"Feature '{f}' cannot be None"
            
    try:
        age = float(input_data["age_years"])
        if age < 0 or age > 125:
            return False, f"Age must be between 0 and 125 years (got {age})"
    except (ValueError, TypeError):
        return False, "Age must be a valid numeric value"
        
    try:
        delay = float(input_data["symptom_to_diagnosis_days"])
        if delay < 0 or delay > 120:
            return False, f"Symptom to diagnosis delay must be between 0 and 120 days (got {delay})"
    except (ValueError, TypeError):
        return False, "Symptom delay must be a valid numeric value"
        
    return True, None


def predict_recovery_time(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Passes user input through the real PySpark PipelineModel.
    Returns:
        dict containing 'prediction_days', 'lower_bound', 'upper_bound',
        'confidence_mae', 'risk_tier', and 'patient_summary'.
    Raises:
        RuntimeError if real model is unavailable.
        ValueError if input validation fails.
    """
    model = load_pipeline_model()
    if model is None:
        error_msg = _load_error or "Real PySpark model is not available."
        raise RuntimeError(f"Cannot perform prediction: {error_msg}")
        
    is_valid, validation_error = validate_input(input_data)
    if not is_valid:
        raise ValueError(validation_error)
        
    spark = get_spark_session()
    from pyspark.sql.types import StructType, StructField, DoubleType, StringType
    
    schema = StructType([
        StructField("age_years", DoubleType(), True),
        StructField("symptom_to_diagnosis_days", DoubleType(), True),
        StructField("gender", StringType(), True),
        StructField("region", StringType(), True),
        StructField("contagion_type", StringType(), True),
        StructField("ethnic_group", StringType(), True),
        StructField("care_location", StringType(), True),
        StructField("severity", StringType(), True),
    ])
    
    row_data = [(
        float(input_data["age_years"]),
        float(input_data["symptom_to_diagnosis_days"]),
        str(input_data["gender"]).strip().lower(),
        str(input_data["region"]).strip().upper(),
        str(input_data["contagion_type"]).strip().lower(),
        str(input_data["ethnic_group"]).strip(),
        str(input_data["care_location"]).strip().lower(),
        str(input_data["severity"]).strip().lower(),
    )]
    
    input_df = spark.createDataFrame(row_data, schema=schema)
    
    # Execute full fitted PipelineModel transformation (Imputer -> StringIndexers -> OHE -> Assembler -> Scaler -> RF)
    output_df = model.transform(input_df)
    result_row = output_df.select("prediction").first()
    
    if result_row is None or result_row[0] is None:
        raise RuntimeError("Model evaluation produced an empty prediction result.")
        
    raw_pred = float(result_row[0])
    mae = MODEL_METRICS["mae"]
    
    lower_bound = max(1.0, round(raw_pred - mae, 1))
    upper_bound = min(60.0, round(raw_pred + mae, 1))
    
    if raw_pred <= 8.0:
        tier = "Rapid Recovery"
        tier_color = "#00A896"
        tier_desc = "Patient profile correlates with faster than average clinical viral clearance."
    elif raw_pred <= 14.0:
        tier = "Standard Recovery"
        tier_color = "#028090"
        tier_desc = "Recovery time aligns with typical clinical course (8 to 14 days)."
    else:
        tier = "Prolonged Recovery"
        tier_color = "#E65100"
        tier_desc = "Patient profile indicates extended recovery duration (> 14 days)."
        
    return {
        "prediction_days": round(raw_pred, 1),
        "exact_days": raw_pred,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "mae": mae,
        "rmse": MODEL_METRICS["rmse"],
        "r2": MODEL_METRICS["r2"],
        "tier": tier,
        "tier_color": tier_color,
        "tier_desc": tier_desc,
        "patient_profile": {
            "Age": f"{input_data['age_years']} years",
            "Symptom Delay": f"{input_data['symptom_to_diagnosis_days']} days",
            "Gender": input_data["gender"].upper(),
            "Department": input_data["region"],
            "Transmission": input_data["contagion_type"],
            "Ethnic Code": input_data["ethnic_group"],
            "Care Setting": input_data["care_location"],
            "Severity": input_data["severity"],
        }
    }
