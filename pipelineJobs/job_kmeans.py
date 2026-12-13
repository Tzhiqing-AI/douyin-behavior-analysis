"""用户分群：KMeans 聚类 + 轮廓系数选 k + 簇画像。

对应设计文档 4.2。
"""
import json
import sys
from pathlib import Path

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import ADS_DIR, DWD_USER_PROFILE, KMEANS_FEATURES, OUT_DIR, ensure_dirs
from joblog import JobLogger
from spark_session import save_parquet, start_spark

def name_cluster(views_median: float, night_ratio: float) -> str:
    """按画像特征自动命名，避免 k 变化时名字与簇错位。

    - 观看中位数 >= 20：高频全时段型
    - 10 ~ 20：中频均衡型
    - 低频里夜间占比 >= 0.5：低活跃夜间型
    - 其余：低活跃日间型
    """
    if views_median >= 20:
        return "高频全时段型"
    if views_median >= 10:
        return "中频均衡型"
    if night_ratio >= 0.5:
        return "低活跃夜间型"
    return "低活跃日间型"


def main() -> None:
    ensure_dirs()
    with JobLogger("job_kmeans"):
        spark = start_spark("job_kmeans")

        profile = spark.read.parquet(str(DWD_USER_PROFILE))
        assembler = VectorAssembler(inputCols=KMEANS_FEATURES, outputCol="raw_features")
        scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                                withMean=True, withStd=True)
        data = scaler.fit(assembler.transform(profile)).transform(
            assembler.transform(profile)
        ).cache()
        print(f"[输入] 用户 {data.count():,}，特征 {KMEANS_FEATURES}")

        evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")

        scores = []
        for k in (3, 4):
            km = KMeans(k=k, seed=42, featuresCol="features", maxIter=50)
            m = km.fit(data)
            s = evaluator.evaluate(m.transform(data))
            scores.append({"k": k, "silhouette": round(s, 4)})
            print(f"[选 k] k={k} 轮廓系数={s:.4f}")

        best_k = max(scores, key=lambda x: x["silhouette"])["k"]
        print(f"[选 k] 最优 k={best_k}")

        km = KMeans(k=best_k, seed=42, featuresCol="features", maxIter=50)
        model = km.fit(data)
        pred = model.transform(data).select(
            "uid", F.col("prediction").alias("cluster"),
            "views", "days", "night_ratio", "finish_rate", "like_rate",
        ).cache()

        prof = pred.groupBy("cluster").agg(
            F.count("*").alias("users"),
            F.round(F.median("views"), 1).alias("views_median"),
            F.round(F.avg("views"), 1).alias("views_mean"),
            F.round(F.median("days"), 1).alias("days_median"),
            F.round(F.avg("night_ratio"), 4).alias("night_ratio"),
            F.round(F.avg("finish_rate"), 4).alias("finish_rate"),
            F.round(F.avg("like_rate"), 4).alias("like_rate"),
        ).orderBy("cluster")

        total = pred.count()
        # 按规模排序后重新编号，保证 0 是最大簇，命名稳定
        rows = sorted(prof.collect(), key=lambda r: -r["users"])
        mapping = {r["cluster"]: i for i, r in enumerate(rows)}

        map_expr = F.create_map(*[F.lit(x) for pair in mapping.items() for x in pair])
        pred = pred.withColumn("cluster_id", map_expr[F.col("cluster")])

        profiles = []
        for r in rows:
            d = r.asDict()
            d["cluster_id"] = mapping[d["cluster"]]
            d["share"] = round(d["users"] / total, 4)
            d["cluster_name"] = name_cluster(d["views_median"], d["night_ratio"])
            profiles.append(d)
        profiles.sort(key=lambda x: x["cluster_id"])

        save_parquet(
            pred.select("uid", "cluster_id", "views", "days",
                        "night_ratio", "finish_rate", "like_rate"),
            f"{ADS_DIR}/user_cluster", coalesce=False,
        )
        save_parquet(spark.createDataFrame(profiles), f"{ADS_DIR}/cluster_profile")
        print("[输出] user_cluster / cluster_profile")

        result = {
            "k_scores": scores,
            "best_k": best_k,
            "silhouette": next(s["silhouette"] for s in scores if s["k"] == best_k),
            "profiles": profiles,
            "total_users": total,
        }
        (OUT_DIR / "kmeans_metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for p in profiles:
            print(f"  簇{p['cluster_id']} {p['cluster_name']}: {p['users']:,} 人 "
                  f"({p['share']:.1%}) 观看中位数={p['views_median']} 夜间={p['night_ratio']}")

        spark.stop()


if __name__ == "__main__":
    main()
