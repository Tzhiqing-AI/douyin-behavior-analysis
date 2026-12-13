"""ALS 参数实验：比较不同 rank/alpha/reg 与冷门视频过滤策略下的 Recall@10。

评估口径：只在「训练集中曝光 >= MIN_ITEM」的视频候选集内评估，
测试样本同步过滤到该候选集，保证与热门基线可比。
"""
import json
import sys
import time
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


def prepare(spark):
    df = spark.read.parquet(str(DWD_BEHAVIOR))
    agg = df.groupBy("uid", "item_id").agg(
        F.count("*").alias("cnt"),
        F.sum("like").alias("like_cnt"),
        F.sum("finish").alias("finish_cnt"),
        F.max("event_time").alias("last_time"),
    )
    weight = F.col("cnt") + 2.0 * F.col("like_cnt") + 0.5 * F.col("finish_cnt")
    inter = agg.withColumn("confidence", F.lit(1.0) + 20.0 * F.log1p(weight))

    w = Window.partitionBy("uid").orderBy(F.col("last_time").desc(), F.col("item_id").desc())
    ranked = inter.withColumn("rn", F.row_number().over(w))
    test = ranked.filter(F.col("rn") == 1).select("uid", "item_id")
    train = ranked.filter(F.col("rn") > 1).drop("rn")
    return train, test


def evaluate(model, train, test, users_df):
    raw = model.recommendForUserSubset(users_df, TOP_N * 3)
    recs = raw.select("uid", F.posexplode("recommendations").alias("pos", "rec")).select(
        "uid", F.col("rec.item_id").alias("item_id"), F.col("rec.rating").alias("score")
    )
    seen = train.select("uid", "item_id")
    filtered = recs.join(seen, ["uid", "item_id"], "left_anti")
    w = Window.partitionBy("uid").orderBy(F.col("score").desc())
    topn = filtered.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= TOP_N)
    hit = topn.join(test, ["uid", "item_id"], "inner").select("uid").distinct().count()
    n = test.select("uid").distinct().count()
    return hit / n if n else 0.0, n, topn.select("item_id").distinct().count()


def main():
    ensure_dirs()
    spark = start_spark("tune_als")
    train, test = prepare(spark)

    item_cnt = train.groupBy("item_id").count()
    user_cnt = train.groupBy("uid").count()

    warm_items = item_cnt.filter(F.col("count") >= MIN_ITEM).select("item_id")
    train_w = train.join(warm_items, "item_id").cache()
    test_w = test.join(warm_items, "item_id").join(
        user_cnt.filter(F.col("count") >= MIN_USER).select("uid"), "uid"
    ).cache()
    users = test_w.select("uid").distinct()

    n_train = train_w.count()
    n_test = test_w.count()
    n_users = users.count()
    n_items = warm_items.count()
    print(f"[候选集] 训练 {n_train:,} / 测试 {n_test:,} / 用户 {n_users:,} / 视频 {n_items:,}")

    # 热门基线（同一候选集与同一测试集）
    hot = train_w.groupBy("item_id").count().orderBy(F.col("count").desc()).limit(TOP_N)
    hot_list = [r["item_id"] for r in hot.collect()]
    base_hit = test_w.filter(F.col("item_id").isin(hot_list)).select("uid").distinct().count()
    base = base_hit / n_users
    print(f"[基线] 热门 Recall@10 = {base:.4%}")

    grid = [
        dict(rank=16, regParam=0.1, alpha=20.0),
        dict(rank=32, regParam=0.08, alpha=20.0),
        dict(rank=32, regParam=0.05, alpha=10.0),
        dict(rank=64, regParam=0.1, alpha=40.0),
        dict(rank=16, regParam=0.2, alpha=40.0),
    ]
    results = []
    for g in grid:
        t0 = time.time()
        als = ALS(
            userCol="uid", itemCol="item_id", ratingCol="confidence",
            implicitPrefs=True, coldStartStrategy="drop", maxIter=12,
            nonnegative=True, **g,
        )
        model = als.fit(train_w)
        recall, n, rec_items = evaluate(model, train_w, test_w, users)
        elapsed = round(time.time() - t0, 1)
        row = {**g, "recall": round(recall, 4), "coverage": round(rec_items / n_items, 4),
               "users": n, "sec": elapsed}
        results.append(row)
        print(f"[结果] rank={g['rank']} reg={g['regParam']} alpha={g['alpha']} "
              f"Recall@10={recall:.4%} 覆盖率={rec_items / n_items:.2%} 耗时={elapsed}s")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "als_tuning.json").write_text(
        json.dumps({"baseline": round(base, 4), "candidates": n_items,
                    "users": n_users, "results": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    spark.stop()


if __name__ == "__main__":
    main()
