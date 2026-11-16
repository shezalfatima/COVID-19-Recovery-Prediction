from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("COVID19_Colombia_Preprocessing")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/workspace/data/gt2j-8ykr.csv")
)
print("Rows loaded:", df.count())

# 1. Rename Spanish columns to English
df = (
    df.withColumnRenamed("edad", "age")
      .withColumnRenamed("unidad_medida", "age_unit")
      .withColumnRenamed("sexo", "gender")
      .withColumnRenamed("departamento_nom", "region")
      .withColumnRenamed("fuente_tipo_contagio", "contagion_type")
      .withColumnRenamed("ubicacion", "care_location")
      .withColumnRenamed("estado", "severity")
      .withColumnRenamed("recuperado", "recovery_status")
      .withColumnRenamed("per_etn_", "ethnic_group")
      .withColumnRenamed("fecha_diagnostico", "diagnosis_date")
      .withColumnRenamed("fecha_recuperado", "recovery_date")
      .withColumnRenamed("fecha_inicio_sintomas", "symptom_start_date")
)

# 2. Clean text columns: lowercase, remove spaces, turn "N/A" into null
text_cols = ["gender", "contagion_type", "care_location",
             "severity", "recovery_status"]
for c in text_cols:
    df = df.withColumn(c, F.lower(F.trim(F.col(c))))
    df = df.withColumn(
        c, F.when(F.col(c) == "n/a", None).otherwise(F.col(c))
    )

# 3. Keep only recovered patients (only they have a recovery time)
df = df.filter(F.col("recovery_status") == "recuperado")
print("Recovered patients:", df.count())

# 4. Target column: days from diagnosis to recovery
df = df.withColumn(
    "days_to_recovery",
    F.datediff(F.to_date("recovery_date"), F.to_date("diagnosis_date")).cast("double")
)
df = df.filter(
    F.col("days_to_recovery").isNotNull()
    & (F.col("days_to_recovery") > 0)
    & (F.col("days_to_recovery") <= 60)
)
print("Rows after target cleaning:", df.count())

# 5. Convert age to years (1 = years, 2 = months, 3 = days)
df = df.withColumn(
    "age_years",
    F.when(F.col("age_unit") == 1, F.col("age"))
     .when(F.col("age_unit") == 2, F.col("age") / 12.0)
     .when(F.col("age_unit") == 3, F.col("age") / 365.0)
     .otherwise(F.col("age"))
     .cast("double")
)

# 6. Clinical feature: days between symptom start and diagnosis
#    Negative values are invalid, so we set them to null
df = df.withColumn(
    "symptom_to_diagnosis_days",
    F.datediff(F.to_date("diagnosis_date"), F.to_date("symptom_start_date")).cast("double")
)
df = df.withColumn(
    "symptom_to_diagnosis_days",
    F.when(F.col("symptom_to_diagnosis_days") < 0, None)
     .otherwise(F.col("symptom_to_diagnosis_days"))
)

# 7. Fill missing categorical values with "unknown"
cat_cols = ["gender", "region", "contagion_type", "ethnic_group",
            "care_location", "severity"]
df = df.withColumn("ethnic_group", F.col("ethnic_group").cast("string"))
df = df.fillna("unknown", subset=cat_cols)

# 8. Keep only the columns we need
final_df = df.select(
    "days_to_recovery", "age_years", "symptom_to_diagnosis_days",
    "gender", "region", "contagion_type", "ethnic_group",
    "care_location", "severity"
)

print("\n===== MISSING VALUES AFTER PREPROCESSING =====")
final_df.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in final_df.columns
]).show(vertical=True)

print("===== TARGET SUMMARY (days_to_recovery) =====")
final_df.select("days_to_recovery").describe().show()

print("===== SAMPLE PREPROCESSED ROWS =====")
final_df.show(10, truncate=False)

# 9. Save the clean data (parquet for Spark, csv for the dashboard)
final_df.write.mode("overwrite").parquet("/workspace/data/preprocessed_parquet")
(
    final_df.coalesce(1)
    .write.mode("overwrite")
    .option("header", True)
    .csv("/workspace/data/preprocessed_csv")
)
print("Saved: /workspace/data/preprocessed_parquet")
print("Saved: /workspace/data/preprocessed_csv")

spark.stop()