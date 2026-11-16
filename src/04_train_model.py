import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
)
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark = (
    SparkSession.builder
    .appName("COVID19_Colombia_RandomForest")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# 1. Load the preprocessed data
data_dir = "/workspace/data" if os.path.exists("/workspace/data") else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")).replace("\\", "/")
df = spark.read.parquet(f"{data_dir}/preprocessed_parquet")

label_col = "days_to_recovery"
numeric_cols = ["age_years", "symptom_to_diagnosis_days"]
categorical_cols = ["gender", "region", "contagion_type",
                    "ethnic_group", "care_location", "severity"]

# 2. Split into training (80%) and testing (20%) sets
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("Training rows:", train_df.count())
print("Testing rows :", test_df.count())

# 3. Pipeline stages
imputed_cols = [c + "_imputed" for c in numeric_cols]
indexed_cols = [c + "_indexed" for c in categorical_cols]
encoded_cols = [c + "_encoded" for c in categorical_cols]

# 3a. Fill missing numeric values with the median
imputer = Imputer(inputCols=numeric_cols, outputCols=imputed_cols,
                  strategy="median")

# 3b. Convert text categories to numbers, then to one-hot vectors
indexers = [
    StringIndexer(inputCol=c, outputCol=i, handleInvalid="keep")
    for c, i in zip(categorical_cols, indexed_cols)
]
encoder = OneHotEncoder(inputCols=indexed_cols, outputCols=encoded_cols,
                        handleInvalid="keep")

# 3c. Combine all features into one vector
assembler = VectorAssembler(inputCols=imputed_cols + encoded_cols,
                            outputCol="raw_features", handleInvalid="keep")

# 3d. Normalize (scale) the features
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                        withMean=False, withStd=True)

# 3e. Random Forest regression model
rf = RandomForestRegressor(featuresCol="features", labelCol=label_col,
                           predictionCol="prediction",
                           numTrees=30, maxDepth=8, seed=42)

pipeline = Pipeline(stages=[imputer] + indexers +
                    [encoder, assembler, scaler, rf])

# 4. Train on training data only, then predict on test data
model = pipeline.fit(train_df)
predictions = model.transform(test_df)

print("\n===== SAMPLE PREDICTIONS =====")
predictions.select(label_col, "prediction").show(10, truncate=False)

# 5. Evaluate the model
def score(metric, data, col="prediction"):
    return RegressionEvaluator(labelCol=label_col, predictionCol=col,
                               metricName=metric).evaluate(data)

rmse = score("rmse", predictions)
mae = score("mae", predictions)
r2 = score("r2", predictions)

# 6. Baseline: always predict the average recovery days of training data
train_mean = train_df.agg(F.avg(label_col)).first()[0]
baseline = test_df.withColumn("baseline_pred", F.lit(float(train_mean)))
base_rmse = score("rmse", baseline, "baseline_pred")
base_mae = score("mae", baseline, "baseline_pred")

print("\n===== MODEL EVALUATION (Random Forest) =====")
print(f"RMSE: {rmse:.4f} days")
print(f"MAE : {mae:.4f} days")
print(f"R2  : {r2:.4f}")

print("\n===== BASELINE (always predict the average) =====")
print(f"Baseline RMSE: {base_rmse:.4f} days")
print(f"Baseline MAE : {base_mae:.4f} days")

# 7. Save predictions (for the graph) and the trained model
(
    predictions.select(label_col, "prediction")
    .write.mode("overwrite").option("header", True)
    .csv(f"{data_dir}/predictions")
)
model.write().overwrite().save(f"{data_dir}/random_forest_model")
print(f"\nPredictions saved to {data_dir}/predictions")
print(f"Model saved to {data_dir}/random_forest_model")

spark.stop()