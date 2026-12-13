"""SparkSession 工厂。

统一设置低内存参数（集群单节点 1 核 / 2-3G）：
- driver-memory 1200m，禁用 broadcast join（防 OOM），shuffle 分区压到 4
- 调用方只需 start_spark("作业名")
"""
import os
import sys

from config import DRIVER_MEMORY, SPARK_MASTER, SHUFFLE_PARTITIONS


def _setup_environment() -> None:
    """JVM 启动前设置 Worker 解释器。spark-submit 下 sys.executable 即 python3。"""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def start_spark(app_name: str):
    _setup_environment()

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master(SPARK_MASTER)
        .appName(app_name)
        .config("spark.driver.memory", DRIVER_MEMORY)
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS))
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")   # 禁用广播，防 OOM
        .config("spark.driver.maxResultSize", "256m")
        .config("spark.network.timeout", "600s")
        .config("spark.sql.session.timeZone", "Asia/Shanghai")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def save_parquet(df, path, coalesce=True) -> None:
    """写 Parquet。小结果表合并成单文件；大表（DWD 分区表）不合并。"""
    if coalesce:
        df = df.coalesce(1)
    df.write.mode("overwrite").parquet(str(path))
