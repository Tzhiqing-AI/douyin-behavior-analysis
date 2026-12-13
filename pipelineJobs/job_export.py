"""结果导出：把 HDFS 上的 ADS 表转成单文件 CSV，落到 VM 本地 export/ 目录。

Windows 端取回这些 CSV 后由 build_sqlite.py 建库。
"""
import os
import shutil
import sys
from pathlib import Path

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import ADS_DIR, EXPORT_DIR, MODEL_DIR, ensure_dirs
from joblog import JobLogger
from spark_session import start_spark

# ADS 表：HDFS 路径 -> CSV 文件名
TABLES = [
    (f"{ADS_DIR}/kpi", "kpi"),
    (f"{ADS_DIR}/daily", "daily"),
    (f"{ADS_DIR}/hour", "hour"),
    (f"{ADS_DIR}/channel", "channel"),
    (f"{ADS_DIR}/duration", "duration"),
    (f"{ADS_DIR}/longtail", "longtail"),
    (f"{ADS_DIR}/item_dist", "item_dist"),
    (f"{ADS_DIR}/cluster_profile", "cluster_profile"),
    (f"{ADS_DIR}/user_cluster", "user_cluster"),
    (f"{ADS_DIR}/rec_result", "rec_result"),
    (f"{ADS_DIR}/rec_popular", "rec_popular"),
]


def export_one(spark, hdfs_path, name):
    df = spark.read.parquet(str(hdfs_path))
    tmp_dir = EXPORT_DIR / f"_tmp_{name}"
    # 关键：集群默认 FS 是 HDFS，写本地目录必须显式加 file:// 前缀
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"file://{tmp_dir}")

    # 把 part 文件重命名为 <name>.csv，删除临时目录
    out_file = EXPORT_DIR / f"{name}.csv"
    if out_file.exists():
        out_file.unlink()
    part = next(
        f for f in tmp_dir.iterdir() if f.name.startswith("part-") and f.suffix == ".csv"
    )
    shutil.move(str(part), str(out_file))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[导出] {name}: {out_file.stat().st_size:,} bytes -> {out_file}")


def main() -> None:
    ensure_dirs()
    with JobLogger("job_export"):
        spark = start_spark("job_export")

        for hdfs_path, name in TABLES:
            export_one(spark, hdfs_path, name)

        # 复制评估 JSON 到 export 目录，取回时一个目录拿全
        import json
        from config import OUT_DIR

        for jf in ("als_metrics.json", "kmeans_metrics.json", "predict_metrics.json"):
            src = OUT_DIR / jf
            if src.exists():
                shutil.copy(src, EXPORT_DIR / jf)
                print(f"[导出] {jf}")

        spark.stop()
        print("[完成] 结果导出")


if __name__ == "__main__":
    main()
