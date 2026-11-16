from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("COVID19_Colombia_DashboardData")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

clean = spark.read.parquet("/workspace/data/preprocessed_parquet")
preds = (
    spark.read.option("header", True).option("inferSchema", True)
    .csv("/workspace/data/predictions")
)

def save(frame, name):
    (
        frame.coalesce(1)
        .write.mode("overwrite").option("header", True)
        .csv(f"/workspace/data/dashboard/{name}")
    )
    print("Saved:", name)

# 1. Actual vs predicted: average prediction for each actual recovery day
actual_vs_pred = (
    preds.groupBy("days_to_recovery")
    .agg(F.round(F.avg("prediction"), 2).alias("avg_predicted"),
         F.count("*").alias("patients"))
    .withColumnRenamed("days_to_recovery", "actual_days")
    .orderBy("actual_days")
)
print("\n===== ACTUAL VS PREDICTED (by actual day) =====")
actual_vs_pred.show(15)
save(actual_vs_pred, "actual_vs_predicted")

# 2. Random sample of 1000 test patients (for a scatter chart)
sample = preds.sample(False, 0.02, seed=42).limit(1000)
save(sample, "sample_actual_vs_predicted")

# 3. Average recovery days by age group
by_age = (
    clean.withColumn(
        "age_group",
        F.when(F.col("age_years") < 18, "0-17")
         .when(F.col("age_years") < 30, "18-29")
         .when(F.col("age_years") < 45, "30-44")
         .when(F.col("age_years") < 60, "45-59")
         .when(F.col("age_years") < 75, "60-74")
         .otherwise("75+")
    )
    .groupBy("age_group")
    .agg(F.round(F.avg("days_to_recovery"), 2).alias("avg_recovery_days"),
         F.count("*").alias("patients"))
    .orderBy("age_group")
)
print("\n===== BY AGE GROUP =====")
by_age.show()
save(by_age, "by_age_group")

# 4. Top 10 regions by number of patients
by_region = (
    clean.groupBy("region")
    .agg(F.round(F.avg("days_to_recovery"), 2).alias("avg_recovery_days"),
         F.count("*").alias("patients"))
    .orderBy(F.desc("patients"))
    .limit(10)
)
print("\n===== TOP 10 REGIONS =====")
by_region.show()
save(by_region, "by_region")

# 5. By gender and by contagion type
by_gender = (
    clean.groupBy("gender")
    .agg(F.round(F.avg("days_to_recovery"), 2).alias("avg_recovery_days"),
         F.count("*").alias("patients"))
)
print("\n===== BY GENDER =====")
by_gender.show()
save(by_gender, "by_gender")

by_contagion = (
    clean.groupBy("contagion_type")
    .agg(F.round(F.avg("days_to_recovery"), 2).alias("avg_recovery_days"),
         F.count("*").alias("patients"))
    .orderBy(F.desc("patients"))
)
print("\n===== BY CONTAGION TYPE =====")
by_contagion.show()
save(by_contagion, "by_contagion_type")

spark.stop()