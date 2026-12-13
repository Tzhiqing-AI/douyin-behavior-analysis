"""推荐融合实验：ALS 候选 + 热门候选，按加权排名融合后评估。

目的：验证在极稀疏数据上，混合推荐能否超过纯热门基线。
"""
import json
import sys
from pathlib import Path

from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import DWD_BEHAVIOR, EVAL_DIR, TOP_N, ensure_dirs
from spark_session import start_spark

MIN_ITEM = 5
MIN_USER = 5
CAND = 50


def prepare(spark):
    df = spark.read.parquet(str(DWD_BEHAVIOR))
    agg = df.groupBy("uid", "item_id").agg(
        F.count("*").alias("cnt"), F.sum("like").alias("like_cnt"),
        F.sum("finish").alias("finish_cnt"), F.max("event_time").alias("last_time"),
    )
    weight = F.col("cnt") + 2.0 * F.col("like_cnt") + 0.5 * F.col("finish_cnt")
    inter = agg.withColumn("confidence", F.lit(1.0) + 20.0 * F.log1p(weight))
    w = Window.partitionBy("uid").orderBy(F.col("last_time").desc(), F.col("item_id").desc())
    ranked = inter.withColumn("rn", F.row_number().over(w))
    test = ranked.filter(F.col("rn") == 1).select("uid", "item_id")
    train = ranked.filter(F.col("rn") > 1).drop("rn")
    return train, test


def main():
    ensure_dirs()
    spark = start_spark("fuse_als")
    train, test = prepare(spark)

    warm = train.groupBy("item_id").count().filter(F.col("count") >= MIN_ITEM).select("item_id")
    users_ok = train.groupBy("uid").count().filter(F.col("count") >= MIN_USER).select("uid")

    tr = train.join(warm, "item_id").cache()
    te = test.join(warm, "item_id").join(users_ok, "uid").cache()
    users = te.select("uid").distinct()
    n_users = users.count()
    n_items = warm.count()
    print(f"[候选集] 测试交互 {te.count():,}，用户 {n_users:,}，视频 {n_items:,}")

    # 热门分数：归一化曝光量
    pop = tr.groupBy("item_id").count().withColumnRenamed("count", "pop_cnt")
    max_pop = pop.agg(F.max("pop_cnt")).collect()[0][0]
    pop = pop.withColumn("pop_score", F.col("pop_cnt") / F.lit(max_pop))
    hot_top = pop.orderBy(F.col("pop_score").desc()).limit(CAND).select("item_id", "pop_score")
    hot_all = hot_top.crossJoin(users).select("uid", "item_id", "pop_score")

    # ALS 候选
    als = ALS(userCol="uid", itemCol="item_id", ratingCol="confidence",
              implicitPrefs=True, coldStartStrategy="drop", maxIter=12,
              nonnegative=True, rank=16, regParam=0.1, alpha=20.0)
    model = als.fit(tr)
    raw = model.recommendForUserSubset(users, CAND)
    als_recs = raw.select("uid", F.posexplode("recommendations").alias("pos", "rec")).select(
        "uid", F.col("rec.item_id").alias("item_id"), F.col("rec.rating").alias("als_raw"), "pos"
    )
    # 用排名构造分数，避免与流行度量纲不一致
    als_recs = als_recs.withColumn("als_score", F.lit(1.0) / (F.col("pos") + 1.0))

    seen = tr.select("uid", "item_id")
    a = als_recs.select("uid", "item_id", "als_score")
    h = hot_all.select("uid", "item_id", "pop_score")
    cand = a.join(h, ["uid", "item_id"], "full_outer").fillna({"als_score": 0.0, "pop_score": 0.0})
    cand = cand.join(seen.withColumn("seen", F.lit(1)), ["uid", "item_id"], "left") \
               .filter(F.col("seen").isNull()).drop("seen").cache()

    results = []
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        score = w * F.col("als_score") + (1.0 - w) * F.col("pop_score")
        ranked = cand.withColumn("score", score)
        ww = Window.partitionBy("uid").orderBy(F.col("score").desc(), F.col("item_id"))
        topn = ranked.withColumn("rk", F.row_number().over(ww)).filter(F.col("rk") <= TOP_N)
        hit = topn.join(te, ["uid", "item_id"], "inner").select("uid").distinct().count()
        recall = hit / n_users
        cov = topn.select("item_id").distinct().count() / n_items
        results.append({"w_als": w, "recall": round(recall, 4), "coverage": round(cov, 4)})
        print(f"[融合] w_als={w} Recall@10={recall:.4%} 覆盖率={cov:.2%}")

    best = max(results, key=lambda x: x["recall"])
    print(f"[最优] w_als={best['w_als']} Recall@10={best['recall']:.4%}")
    (EVAL_DIR / "als_fusion.json").write_text(
        json.dumps({"users": n_users, "candidates": n_items,
                    "results": results, "best": best}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    spark.stop()


if __name__ == "__main__":
    main()
