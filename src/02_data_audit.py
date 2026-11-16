from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("COVID19_Colombia_Audit")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/workspace/data/gt2j-8ykr.csv")
)

total = df.count()
print("Total rows:", total)

# 1. Missing values in every column
missing = df.select([
    F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in df.columns
]).first().asDict()

print("\n===== MISSING VALUES PER COLUMN =====")
for name, count in missing.items():
    pct = count * 100.0 / total
    print(f"{name:25s} {count:8d}  ({pct:5.2f}%)")

# 2. Category counts for important columns
print("\n===== CATEGORY COUNTS =====")
for c in ["sexo", "fuente_tipo_contagio", "ubicacion", "estado",
          "recuperado", "tipo_recuperacion", "unidad_medida"]:
    print(f"\n--- {c} ---")
    df.groupBy(c).count().orderBy(F.desc("count")).show(10, truncate=False)

# 3. Top 5 departments (region)
print("\n===== TOP 5 DEPARTMENTS =====")
df.groupBy("departamento_nom").count().orderBy(F.desc("count")).show(5, truncate=False)

# 4. Age summary
print("\n===== AGE SUMMARY =====")
df.select("edad").describe().show()

spark.stop()