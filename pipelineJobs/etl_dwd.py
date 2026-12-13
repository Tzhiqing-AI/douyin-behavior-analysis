"""ETL：HDFS 原始 CSV → 清洗后的 Parquet 宽表（DWD 层，按日期分区）。

清洗规则对应设计文档 5.1：
1. 删除行号列
2. real_time 解析为 timestamp，date 解析为 date
3. H 与 real_time 的小时交叉校验，以 real_time 为准
4. duration_time = 0 的记录统计后保留，供后续核对
5. 按 (uid, item_id, event_time) 去重
6. 城市编码保留原样，不做映射
"""
import sys
from pathlib import Path

from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import DWD_BEHAVIOR, RAW_CSV
from spark_session import start_spark


def main() -> None:
    spark = start_spark("etl_dwd")

    raw = spark.read.csv(str(RAW_CSV), header=True, inferSchema=True)
    print(f"[读取] 原始记录数 {raw.count():,}，列数 {len(raw.columns)}")

    drop_cols = [c for c in raw.columns if c in ("_c0", "Unnamed: 0")]
    df = raw.drop(*drop_cols)

    df = (
        df.withColumn("event_time", F.to_timestamp("real_time"))
        .withColumn("dt", F.to_date("date"))
    )

    df = df.withColumn("event_hour", F.hour("event_time"))
    mismatch = df.filter(F.col("H") != F.col("event_hour")).count()
    print(f"[校验] H 与 real_time 小时不一致的记录 {mismatch:,} 条，已统一使用 real_time")

    zero_duration = df.filter(F.col("duration_time") <= 0).count()
    print(f"[校验] duration_time <= 0 的记录 {zero_duration:,} 条（保留，供后续核对）")

    before = df.count()
    df = df.dropDuplicates(["uid", "item_id", "event_time"])
    after = df.count()
    print(f"[去重] {before:,} -> {after:,}，删除 {before - after:,} 条")

    dwd = df.select(
        F.col("uid").cast("long").alias("uid"),
        F.col("item_id").cast("long").alias("item_id"),
        F.col("author_id").cast("long").alias("author_id"),
        F.col("music_id").cast("long").alias("music_id"),
        F.col("user_city").cast("int").alias("user_city"),
        F.col("item_city").cast("int").alias("item_city"),
        F.col("channel").cast("int").alias("channel"),
        F.col("finish").cast("int").alias("finish"),
        F.col("like").cast("int").alias("like"),
        F.col("duration_time").cast("int").alias("duration_time"),
        F.col("event_time"),
        F.col("dt"),
        F.col("event_hour").alias("hour"),
    )

    dwd.write.mode("overwrite").partitionBy("dt").parquet(str(DWD_BEHAVIOR))
    print(f"[写出] {DWD_BEHAVIOR}")

    spark.read.parquet(str(DWD_BEHAVIOR)).createOrReplaceTempView("t")
    summary = spark.sql("""
        SELECT COUNT(*) AS pv,
               COUNT(DISTINCT uid) AS uv,
               COUNT(DISTINCT item_id) AS items,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate,
               MIN(dt) AS min_dt,
               MAX(dt) AS max_dt
        FROM t
    """).collect()[0].asDict()
    print("[汇总]", summary)

    spark.stop()


if __name__ == "__main__":
    main()
