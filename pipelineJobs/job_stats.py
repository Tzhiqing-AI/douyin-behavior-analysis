"""统计作业：DWD 宽表 → 用户画像 / 视频统计 / ADS 指标表。

对应设计文档 4.1 行为总览：
- 核心指标、每日趋势、时段分布、内容长尾、渠道对比、时长分布
"""
import sys
from pathlib import Path

from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import (
    ADS_DIR,
    DWD_BEHAVIOR,
    DWD_ITEM_STATS,
    DWD_USER_PROFILE,
)
from spark_session import save_parquet, start_spark


def build_user_profile(spark, df):
    """用户粒度画像，供分群与预测复用。"""
    profile = df.groupBy("uid").agg(
        F.count("*").alias("views"),
        F.countDistinct("item_id").alias("unique_items"),
        F.countDistinct("dt").alias("days"),
        F.sum("finish").alias("finish_cnt"),
        F.sum("like").alias("like_cnt"),
        F.avg(
            F.when((F.col("hour") >= 20) | (F.col("hour") <= 2), 1.0).otherwise(0.0)
        ).alias("night_ratio"),
        F.avg("duration_time").alias("avg_duration"),
    )
    profile = (
        profile.withColumn("finish_rate", F.col("finish_cnt") / F.col("views"))
        .withColumn("like_rate", F.col("like_cnt") / F.col("views"))
        .withColumn("log_views", F.log1p("views"))
        .withColumn("log_days", F.log1p("days"))
    )
    save_parquet(profile, f"{DWD_USER_PROFILE}")
    print(f"[DWD] 用户画像 -> {DWD_USER_PROFILE}")
    return profile


def build_item_stats(spark, df):
    """视频粒度统计，供冷启动与热度特征复用。"""
    stats = df.groupBy("item_id").agg(
        F.count("*").alias("exposure"),
        F.sum("finish").alias("finish_cnt"),
        F.sum("like").alias("like_cnt"),
        F.max("duration_time").alias("duration_time"),
        F.first("author_id", ignorenulls=True).alias("author_id"),
        F.countDistinct("uid").alias("unique_users"),
    )
    stats = (
        stats.withColumn("finish_rate", F.col("finish_cnt") / F.col("exposure"))
        .withColumn("like_rate", F.col("like_cnt") / F.col("exposure"))
    )
    save_parquet(stats, f"{DWD_ITEM_STATS}")
    print(f"[DWD] 视频统计 -> {DWD_ITEM_STATS}")
    return stats


def build_ads(spark):
    df = spark.read.parquet(str(DWD_BEHAVIOR))
    df.createOrReplaceTempView("t")

    kpi = spark.sql("""
        SELECT COUNT(*) AS pv,
               COUNT(DISTINCT uid) AS uv,
               COUNT(DISTINCT item_id) AS items,
               COUNT(DISTINCT author_id) AS authors,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate,
               ROUND(AVG(duration_time), 2) AS avg_duration,
               CAST(MIN(dt) AS STRING) AS min_dt,
               CAST(MAX(dt) AS STRING) AS max_dt
        FROM t
    """)
    save_parquet(kpi, f"{ADS_DIR}/kpi")
    print("[ADS] kpi")

    daily = spark.sql("""
        SELECT CAST(dt AS STRING) AS dt,
               COUNT(*) AS pv,
               COUNT(DISTINCT uid) AS uv,
               COUNT(DISTINCT item_id) AS items,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate
        FROM t
        GROUP BY dt
        ORDER BY dt
    """)
    save_parquet(daily, f"{ADS_DIR}/daily")
    print("[ADS] daily")

    hourly = spark.sql("""
        SELECT hour,
               COUNT(*) AS pv,
               COUNT(DISTINCT uid) AS uv,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate
        FROM t
        GROUP BY hour
        ORDER BY hour
    """)
    save_parquet(hourly, f"{ADS_DIR}/hour")
    print("[ADS] hour")

    channel = spark.sql("""
        SELECT channel,
               COUNT(*) AS pv,
               COUNT(DISTINCT uid) AS uv,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate
        FROM t
        GROUP BY channel
        ORDER BY pv DESC
    """)
    save_parquet(channel, f"{ADS_DIR}/channel")
    print("[ADS] channel")

    duration = spark.sql("""
        SELECT CASE
                 WHEN duration_time <= 5 THEN '0-5s'
                 WHEN duration_time <= 10 THEN '6-10s'
                 WHEN duration_time <= 15 THEN '11-15s'
                 WHEN duration_time <= 30 THEN '16-30s'
                 WHEN duration_time <= 60 THEN '31-60s'
                 ELSE '60s+'
               END AS duration_bucket,
               MIN(duration_time) AS sort_key,
               COUNT(*) AS pv,
               ROUND(AVG(finish), 4) AS finish_rate,
               ROUND(AVG(`like`), 4) AS like_rate
        FROM t
        GROUP BY duration_bucket
        ORDER BY sort_key
    """)
    save_parquet(duration, f"{ADS_DIR}/duration")
    print("[ADS] duration")

    longtail = spark.sql("""
        WITH item_cnt AS (
            SELECT item_id, COUNT(*) AS cnt FROM t GROUP BY item_id
        ),
        ranked AS (
            SELECT cnt, ROW_NUMBER() OVER (ORDER BY cnt DESC, item_id) AS rn,
                   SUM(cnt) OVER () AS total
            FROM item_cnt
        ),
        cum AS (
            SELECT rn, cnt, total,
                   SUM(cnt) OVER (ORDER BY rn ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_cnt
            FROM ranked
        ),
        bucketed AS (
            SELECT NTILE(100) OVER (ORDER BY rn) AS bucket, cum_cnt, total
            FROM cum
        )
        SELECT bucket AS top_percent,
               ROUND(MAX(cum_cnt) / MAX(total), 6) AS cum_share
        FROM bucketed
        GROUP BY bucket
        ORDER BY bucket
    """)
    save_parquet(longtail, f"{ADS_DIR}/longtail")
    print("[ADS] longtail")

    item_dist = spark.sql("""
        SELECT cnt AS interactions, COUNT(*) AS video_num
        FROM (SELECT item_id, COUNT(*) AS cnt FROM t GROUP BY item_id)
        GROUP BY cnt
        ORDER BY cnt
    """)
    save_parquet(item_dist, f"{ADS_DIR}/item_dist")
    print("[ADS] item_dist")


def main() -> None:
    spark = start_spark("job_stats")
    df = spark.read.parquet(str(DWD_BEHAVIOR)).cache()
    print(f"[DWD] 宽表 {df.count():,} 行")

    build_user_profile(spark, df)
    build_item_stats(spark, df)
    build_ads(spark)

    spark.stop()
    print("[完成] 统计作业")


if __name__ == "__main__":
    main()
