"""模型导出：把 Spark GBT 训练结果导出为可移植格式，供 Web 端实时推理。

产出（写到 export_model/ 并复制到 export/）：
- gbt_like.txt / gbt_finish.txt      20 棵决策树的文本结构
- gbt_like_validate.csv / gbt_finish_validate.csv
                                     300 条测试样本 + Spark 原始概率，用于验证
                                     本地复现的打分是否与 Spark 完全一致
- gbt_meta.json                      特征顺序、参数、AUC、树数量

Web 端用纯 numpy 遍历决策树做单条推理，不依赖 Spark。
"""
import json
import shutil
import sys
from pathlib import Path

from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parent

# 兼容多种部署布局，把可能存放公共模块的目录都加入搜索路径：
#   pipelineJobs/../commonUtils/（分层布局）
#   pipelineJobs/（脚本同目录）
#   pipelineJobs/../（扁平布局：config.py、job_predict.py 都在 code/ 下）
for _cand in (ROOT.parent / "commonUtils", ROOT, ROOT.parent):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

if not (ROOT.parent / "commonUtils" / "config.py").exists() and not (ROOT / "config.py").exists() \
        and not (ROOT.parent / "config.py").exists():
    raise SystemExit(
        "找不到 config.py。请确认它位于 commonUtils/、脚本同目录或上一级目录。"
    )

from config import EXPORT_DIR, GBT_PARAMS, OUT_DIR, ensure_dirs
from job_predict import BASE_FEATURES, GBT_SAMPLE_CAP, build_features
from joblog import JobLogger
from spark_session import start_spark

OUT_MODEL = OUT_DIR / "modelExport"
VALIDATE_ROWS = 1000


def export_one(spark, train, test, label, meta):
    n = train.count()
    frac = min(1.0, GBT_SAMPLE_CAP / n) if n else 1.0
    tr = train if frac >= 1.0 else train.sample(fraction=frac, seed=42)
    n_tr = tr.count()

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
    print(f"[{label}] AUC={auc:.4f}  树数量={len(model.trees)}  训练={n_tr:,}")

    # 1. 导出每棵树的文本结构（JSON 遍历 API 在 Spark 3.5 不可用，保留文本）
    chunks = []
    for i, tree in enumerate(model.trees):
        chunks.append(f"###TREE {i}###")
        chunks.append(tree.toDebugString)
    (OUT_MODEL / f"gbt_{label}.txt").write_text("\n".join(chunks), encoding="utf-8")

    # 2. 导出校验样本（特征 + 概率 + rawPrediction + 每棵树预测）
    # 关键：先 cache 采样结果，否则 F.rand() 每次 action 都会重新随机，导致各列错行
    cols = BASE_FEATURES + [label, "probability", "rawPrediction"]
    base = pred.select(*cols).orderBy(F.rand(42)).limit(VALIDATE_ROWS)
    vec = assembler.transform(base).cache()

    sample = vec.select(*cols).toPandas()
    sample["spark_prob"] = sample["probability"].apply(lambda v: float(v[1]))
    sample["raw0"] = sample["rawPrediction"].apply(lambda v: float(v[0]))
    sample["raw1"] = sample["rawPrediction"].apply(lambda v: float(v[1]))
    sample = sample.drop(columns=["probability", "rawPrediction"])

    for i, tree in enumerate(model.trees):
        preds = tree.transform(vec).select("prediction").toPandas()["prediction"]
        sample[f"t{i}"] = [float(v) for v in preds]
    sample.to_csv(OUT_MODEL / f"gbt_{label}_validate.csv", index=False,
                  encoding="utf-8", float_format="%.17g")

    n_trees = len(model.trees)
    tree_sum = sample[[f"t{i}" for i in range(n_trees)]].sum(axis=1)
    diff = (tree_sum - sample["raw1"]).abs()
    print(f"[{label}] 叶子求和 vs raw1 前 3 行:")
    for j in range(3):
        print(f"    sum={tree_sum[j]:.6f}  raw1={sample['raw1'][j]:.6f}")
    print(f"[{label}] |sum-raw1| 最大 {diff.max():.6f}  平均 {diff.mean():.6f}")
    print(f"[{label}] 相关系数 {tree_sum.corr(sample['raw1']):.6f}")

    meta[label] = {
        "auc": round(auc, 4),
        "trees": len(model.trees),
        "trained_rows": n_tr,
        "sampled": n_tr < n,
        "features": BASE_FEATURES,
        "params": GBT_PARAMS,
        "positive_rate": round(float(tr.agg(F.avg(label)).collect()[0][0]), 6),
    }


def main() -> None:
    ensure_dirs()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)

    with JobLogger("job_export_model"):
        spark = start_spark("job_export_model")
        train, test, n_train, n_test = build_features(spark)
        print(f"[数据] 训练 {n_train:,} / 测试 {n_test:,}")

        meta = {}
        for label in ("like", "finish"):
            export_one(spark, train, test, label, meta)

        (OUT_MODEL / "gbt_meta.json").write_text(
            json.dumps({"features": BASE_FEATURES, "tasks": meta},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        for f in OUT_MODEL.iterdir():
            shutil.copy(f, EXPORT_DIR / f.name)
            print(f"[导出] {f.name}: {f.stat().st_size:,} bytes")

        spark.stop()
        print("[完成] 模型已导出到 export/")


if __name__ == "__main__":
    main()
