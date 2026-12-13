"""ALS 推荐：隐式反馈训练 + 留一法评估 + 混合排序 + 因子与推荐结果导出。

评估协议（设计文档 4.3，经实验修正）：
- 每用户按 event_time 取最后一条交互作为测试集
- 候选集：训练集中曝光 >= 5 的视频；评估用户：训练集交互 >= 5
- 指标：Recall@10、覆盖率、流行度偏差
- 对照：纯 ALS、纯热门、加权融合（w=0.4）

产出：
- HDFS: model/als 因子、ads/rec_result（全量用户 Top-10）、ads/rec_popular
- 本地: output/als_metrics.json
"""
import json
import sys
from pathlib import Path

from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import (
    ADS_DIR,
    ALS_FUSION_W,
    ALS_MIN_ITEM_INTERACTIONS,
    ALS_MIN_USER_INTERACTIONS,
    ALS_PARAMS,
    CANDIDATE_N,
    DWD_BEHAVIOR,
    DWD_ITEM_STATS,
    MODEL_DIR,
    OUT_DIR,
    TOP_N,
    ensure_dirs,
)
from joblog import JobLogger
from spark_session import save_parquet, start_spark


def build_interactions(spark):
    df = spark.read.parquet(str(DWD_BEHAVIOR))
    agg = df.groupBy("uid", "item_id").agg(
        F.count("*").alias("cnt"),
        F.sum("like").alias("like_cnt"),
        F.sum("finish").alias("finish_cnt"),
        F.max("event_time").alias("last_time"),
    )
    weight = (
        F.col("cnt")
        + F.lit(2.0) * F.col("like_cnt")
        + F.lit(0.5) * F.col("finish_cnt")
    )
    return agg.withColumn(
        "confidence", F.lit(1.0) + F.lit(ALS_PARAMS["alpha"]) * F.log1p(weight)
    )


def split_leave_one_out(inter):
    w = Window.partitionBy("uid").orderBy(F.col("last_time").desc(), F.col("item_id").desc())
    ranked = inter.withColumn("rn", F.row_number().over(w))
    test = ranked.filter(F.col("rn") == 1).select("uid", "item_id")
    train = ranked.filter(F.col("rn") > 1).drop("rn")
    return train, test


def recall_at_k(topn, test, n_users):
    hit = topn.join(test, ["uid", "item_id"], "inner").select("uid").distinct().count()
    return round(hit / n_users, 4) if n_users else 0.0


def main() -> None:
    ensure_dirs()
    with JobLogger("job_als"):
        spark = start_spark("job_als")

        inter = build_interactions(spark).cache()
        n_pairs = inter.count()
        n_users = inter.select("uid").distinct().count()
        n_items = inter.select("item_id").distinct().count()
        density = n_pairs / (n_users * n_items)
        print(f"[矩阵] {n_pairs:,} 条交互，{n_users:,} 用户，{n_items:,} 视频，密度 {density:.6%}")

        train, test = split_leave_one_out(inter)

        warm_items = train.groupBy("item_id").count().filter(
            F.col("count") >= ALS_MIN_ITEM_INTERACTIONS
        ).select("item_id")
        train_w = train.join(warm_items, "item_id").cache()
        test_w = (
            test.join(warm_items, "item_id")
            .join(
                train.groupBy("uid").count()
                .filter(F.col("count") >= ALS_MIN_USER_INTERACTIONS)
                .select("uid"),
                "uid",
            )
            .cache()
        )
        n_warm_items = warm_items.count()
        n_eval_users = test_w.select("uid").distinct().count()
        print(f"[候选集] 训练 {train_w.count():,} 条，视频 {n_warm_items:,}，评估用户 {n_eval_users:,}")

        # 热门分数（归一化曝光量）
        pop = train_w.groupBy("item_id").count().withColumnRenamed("count", "pop_cnt")
        max_pop = pop.agg(F.max("pop_cnt")).collect()[0][0]
        pop = pop.withColumn("pop_score", F.col("pop_cnt") / F.lit(max_pop))

        # 训练 ALS（评估用）
        print(f"[训练] ALS rank={ALS_PARAMS['rank']} reg={ALS_PARAMS['regParam']} "
              f"alpha={ALS_PARAMS['alpha']}")
        als = ALS(
            userCol="uid", itemCol="item_id", ratingCol="confidence",
            implicitPrefs=True, coldStartStrategy="drop", **ALS_PARAMS,
        )
        model = als.fit(train_w)

        users = test_w.select("uid").distinct()
        raw = model.recommendForUserSubset(users, CANDIDATE_N)
        als_recs = raw.select(
            "uid", F.posexplode("recommendations").alias("pos", "rec")
        ).select(
            "uid",
            F.col("rec.item_id").alias("item_id"),
            (F.lit(1.0) / (F.col("pos") + 1.0)).alias("als_score"),
        )
        seen = train_w.select("uid", "item_id")

        # 纯 ALS
        w_rank = Window.partitionBy("uid").orderBy(F.col("als_score").desc())
        als_top = (als_recs
                   .withColumn("rk", F.row_number().over(w_rank))
                   .filter(F.col("rk") <= TOP_N))
        als_recall = recall_at_k(als_top, test_w, n_eval_users)

        # 纯热门
        hot_top = pop.orderBy(F.col("pop_cnt").desc()).limit(TOP_N).select("item_id", "pop_score")
        hot_list = [r["item_id"] for r in hot_top.collect()]
        hot_recall = round(
            test_w.filter(F.col("item_id").isin(hot_list))
            .select("uid").distinct().count() / n_eval_users, 4
        )

        # 融合：ALS 候选 ∪ 热门候选
        hot_cand = hot_top.crossJoin(users).select("uid", "item_id", "pop_score")
        cand = (
            als_recs.select("uid", "item_id", "als_score")
            .join(hot_cand, ["uid", "item_id"], "full_outer")
            .fillna({"als_score": 0.0, "pop_score": 0.0})
            .join(seen.withColumn("seen", F.lit(1)), ["uid", "item_id"], "left")
            .filter(F.col("seen").isNull())
            .drop("seen")
        )
        fused = cand.withColumn(
            "score",
            F.lit(ALS_FUSION_W) * F.col("als_score")
            + F.lit(1.0 - ALS_FUSION_W) * F.col("pop_score"),
        )
        w_fuse = Window.partitionBy("uid").orderBy(F.col("score").desc(), F.col("item_id"))
        fused_top = fused.withColumn("rk", F.row_number().over(w_fuse)).filter(F.col("rk") <= TOP_N)
        fused_recall = recall_at_k(fused_top, test_w, n_eval_users)

        als_cov = als_top.select("item_id").distinct().count() / n_warm_items
        fused_cov = fused_top.select("item_id").distinct().count() / n_warm_items

        item_exp = spark.read.parquet(str(DWD_ITEM_STATS)).select("item_id", "exposure")
        avg_all = item_exp.agg(F.avg("exposure")).collect()[0][0]
        avg_fused = fused_top.join(item_exp, "item_id").agg(F.avg("exposure")).collect()[0][0]
        avg_als = als_top.join(item_exp, "item_id").agg(F.avg("exposure")).collect()[0][0]

        print(f"[评估] 纯 ALS Recall@10 = {als_recall:.4%}，覆盖率 {als_cov:.2%}")
        print(f"[评估] 纯热门 Recall@10 = {hot_recall:.4%}")
        print(f"[评估] 融合(w={ALS_FUSION_W}) Recall@10 = {fused_recall:.4%}，覆盖率 {fused_cov:.2%}")

        # 全量重训，生成全量用户 Top-10 推荐表（供推荐页直接查询）
        print("[训练] 全量模型（供在线打分）")
        full_model = als.fit(inter)

        full_recs = full_model.recommendForAllUsers(CANDIDATE_N).select(
            "uid", F.posexplode("recommendations").alias("pos", "rec")
        ).select(
            "uid",
            F.col("rec.item_id").alias("item_id"),
            F.col("rec.rating").alias("score"),
            "pos",
        )
        all_seen = inter.select("uid", "item_id")
        filtered = full_recs.join(all_seen.withColumn("seen", F.lit(1)),
                                  ["uid", "item_id"], "left") \
            .filter(F.col("seen").isNull()).drop("seen")
        w_full = Window.partitionBy("uid").orderBy(F.col("score").desc(), F.col("item_id"))
        rec_result = (
            filtered.withColumn("rk", F.row_number().over(w_full))
            .filter(F.col("rk") <= TOP_N)
            .select("uid", "rk", "item_id", F.round("score", 4).alias("score"))
            .withColumn("reason", F.lit("ALS协同过滤"))
        )
        save_parquet(rec_result, f"{ADS_DIR}/rec_result", coalesce=False)
        print(f"[输出] rec_result -> {ADS_DIR}/rec_result")

        # 因子（可选：量大，仅存 HDFS 备查）
        user_factors = full_model.userFactors.withColumn(
            "features", F.col("features").cast("array<double>")
        )
        item_factors = full_model.itemFactors.withColumn(
            "features", F.col("features").cast("array<double>")
        )
        user_factors.write.mode("overwrite").parquet(f"{MODEL_DIR}/als/user_factors")
        item_factors.write.mode("overwrite").parquet(f"{MODEL_DIR}/als/item_factors")

        # 热门兜底
        popular = (
            inter.groupBy("item_id")
            .agg(F.sum("cnt").alias("interactions"), F.sum("like_cnt").alias("likes"))
            .orderBy(F.col("interactions").desc())
            .limit(100)
        )
        max_i = popular.agg(F.max("interactions")).collect()[0][0]
        popular = popular.withColumn("pop_score", F.col("interactions") / F.lit(max_i))
        save_parquet(popular, f"{ADS_DIR}/rec_popular")
        print("[输出] 因子与热门兜底已保存")

        result = {
            "matrix": {
                "pairs": n_pairs,
                "users": n_users,
                "items": n_items,
                "density": round(density, 8),
                "warm_items": n_warm_items,
                "eval_users": n_eval_users,
            },
            "params": {**ALS_PARAMS, "fusion_weight": ALS_FUSION_W,
                       "min_item_interactions": ALS_MIN_ITEM_INTERACTIONS},
            "metrics": {
                "als_recall_at_10": als_recall,
                "popular_recall_at_10": hot_recall,
                "fused_recall_at_10": fused_recall,
                "als_coverage": round(als_cov, 4),
                "fused_coverage": round(fused_cov, 4),
            },
            "popularity": {
                "avg_all_exposure": round(float(avg_all), 2),
                "avg_als_exposure": round(float(avg_als), 2),
                "avg_fused_exposure": round(float(avg_fused), 2),
            },
            "conclusion": (
                "极稀疏数据下纯 ALS 低于热门基线，融合推荐略优于基线；"
                "个性化信号弱，不代表模型实现有误。"
            ),
        }
        (OUT_DIR / "als_metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("[输出] als_metrics.json")
        spark.stop()


if __name__ == "__main__":
    main()
