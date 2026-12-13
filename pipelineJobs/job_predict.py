"""行为预测：点赞 / 完播二分类，Spark MLlib 线性 SVM 与 GBT 对比。

对应设计文档 4.4。全部使用 Spark MLlib，集群无需安装第三方包。
- 时间切分：PREDICT_SPLIT_DATE 之前训练，之后测试
- 所有历史统计量只在训练窗口内计算，避免泄漏
- 预测点赞时不使用当前记录的 finish；预测完播时不使用当前记录的 like
- GBT 在 1 核集群上训练慢，超过 60 万行时抽样训练（结果中标注）
"""
import json
import sys
from pathlib import Path

from pyspark.ml.classification import GBTClassifier, LinearSVC
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

# 公共模块统一放在 ../commonUtils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "commonUtils"))

from config import (
    DWD_BEHAVIOR,
    GBT_PARAMS,
    OUT_DIR,
    PREDICT_SPLIT_DATE,
    ensure_dirs,
)
from joblog import JobLogger
from spark_session import start_spark

BASE_FEATURES = [
    "duration_time", "hour", "channel", "user_views", "item_views",
    "author_views", "user_days", "user_finish_rate", "user_like_rate", "city_match",
]
GBT_SAMPLE_CAP = 600_000


def build_features(spark):
    df = spark.read.parquet(str(DWD_BEHAVIOR)).withColumn("dt", F.to_date("dt"))
    split = F.lit(PREDICT_SPLIT_DATE).cast("date")
    train = df.filter(F.col("dt") <= split).cache()
    test = df.filter(F.col("dt") > split).cache()

    user_stats = train.groupBy("uid").agg(
        F.count("*").alias("user_views"),
        F.countDistinct("dt").alias("user_days"),
        F.avg("finish").alias("user_finish_rate"),
        F.avg("like").alias("user_like_rate"),
    )
    item_stats = train.groupBy("item_id").count().withColumnRenamed("count", "item_views")
    author_stats = train.groupBy("author_id").count().withColumnRenamed("count", "author_views")

    def enrich(x):
        x = (x.join(user_stats, "uid", "left")
             .join(item_stats, "item_id", "left")
             .join(author_stats, "author_id", "left"))
        return x.withColumn(
            "city_match", F.when(F.col("user_city") == F.col("item_city"), 1).otherwise(0)
        ).fillna({
            "user_views": 0, "user_days": 0,
            "user_finish_rate": 0.4, "user_like_rate": 0.01,
            "item_views": 0, "author_views": 0,
        })

    return enrich(train), enrich(test), train.count(), test.count()


def run_svm(train, test, label):
    assembler = VectorAssembler(inputCols=BASE_FEATURES, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                            withMean=True, withStd=True)
    prep = scaler.fit(assembler.transform(train))
    clf = LinearSVC(featuresCol="features", labelCol=label, maxIter=50, regParam=0.01)
    model = clf.fit(prep.transform(assembler.transform(train)))
    pred = model.transform(prep.transform(assembler.transform(test)))
    auc = BinaryClassificationEvaluator(
        labelCol=label, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(pred)
    return round(auc, 4)


def run_gbt(train, test, label):
    n = train.count()
    frac = min(1.0, GBT_SAMPLE_CAP / n) if n else 1.0
    tr = train if frac >= 1.0 else train.sample(fraction=frac, seed=42)
    n_tr = tr.count()
    print(f"[GBT] 训练抽样 {n_tr:,}/{n:,}（frac={frac:.2f}）")

    assembler = VectorAssembler(inputCols=BASE_FEATURES, outputCol="features")
    gbt = GBTClassifier(
        featuresCol="features", labelCol=label,
        maxIter=GBT_PARAMS["maxIter"], maxDepth=GBT_PARAMS["maxDepth"],
        stepSize=GBT_PARAMS["stepSize"], seed=42,
    )
    model = gbt.fit(assembler.transform(tr))
    pred = model.transform(assembler.transform(test))
    auc = BinaryClassificationEvaluator(
        labelCol=label, rawPredictionCol="probability", metricName="areaUnderROC"
    ).evaluate(pred)
    imp = dict(zip(BASE_FEATURES, [round(v, 4) for v in model.featureImportances.toArray()]))
    imp = dict(sorted(imp.items(), key=lambda x: -x[1]))
    return round(auc, 4), imp, n_tr


def main() -> None:
    ensure_dirs()
    with JobLogger("job_predict"):
        spark = start_spark("job_predict")
        train, test, n_train, n_test = build_features(spark)
        print(f"[切分] 训练 {n_train:,}（<= {PREDICT_SPLIT_DATE}），测试 {n_test:,}")

        results = {"split_date": PREDICT_SPLIT_DATE, "train_rows": n_train,
                   "test_rows": n_test, "features": BASE_FEATURES, "tasks": {}}

        for label, note in (("like", "点赞预测"), ("finish", "完播预测")):
            pos = train.agg(F.avg(label)).collect()[0][0]
            print(f"\n[{note}] 训练集正类比例 {pos:.4%}")

            svm_auc = run_svm(train, test, label)
            print(f"[SVM] AUC = {svm_auc}")

            gbt_auc, imp, n_tr = run_gbt(train, test, label)
            print(f"[GBT] AUC = {gbt_auc}")

            results["tasks"][label] = {
                "label_name": note,
                "positive_rate": round(float(pos), 6),
                "svm_auc": svm_auc,
                "gbt_auc": gbt_auc,
                "gbt_train_rows": n_tr,
                "gbt_sampled": n_tr < n_train,
                "feature_importance": imp,
            }

        (OUT_DIR / "predict_metrics.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n[完成] predict_metrics.json")
        spark.stop()


if __name__ == "__main__":
    main()
