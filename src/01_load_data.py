from pyspark.sql import SparkSession

# 1. Start a Spark session (entry point to Spark)
spark = (
    SparkSession.builder
    .appName("COVID19_Colombia_LoadData")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# 2. Load the CSV file into a Spark DataFrame
df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("/workspace/data/gt2j-8ykr.csv")
)

# 3. Basic information about the dataset
print("Total rows   :", df.count())
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns)

print("\nSchema (data types):")
df.printSchema()

print("\nFirst 5 rows:")
df.show(5, truncate=False)

spark.stop()