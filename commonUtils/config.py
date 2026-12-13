"""项目统一配置。

通过环境变量 RUN_ENV 切换部署方式：
- cluster（默认）：数据与模型存 HDFS，评估结果 / CSV 导出存 VM 本地文件系统
- local：全部走 Windows 本地目录（调试用，需设 RUN_ENV=local）
"""
import os
from pathlib import Path

RUN_ENV = os.environ.get("RUN_ENV", "cluster")
BASE_DIR = Path(__file__).resolve().parent          # commonUtils/
PROJECT_DIR = BASE_DIR.parent                       # 项目根目录

# ---------- 集群 ----------
HDFS_FS = os.environ.get("HDFS_FS", "hdfs://hadoopserver01:8020")
HDFS_BASE = f"{HDFS_FS}/data/douyin"

# ---------- 输出（driver 本地文件系统） ----------
# 集群上：/root/bigdata/output 与 /root/bigdata/export
OUT_DIR = PROJECT_DIR.parent / "output"
EXPORT_DIR = PROJECT_DIR.parent / "export"

if RUN_ENV == "cluster":
    RAW_CSV = f"{HDFS_BASE}/raw/douyin_dataset.csv"
    DWD_DIR = f"{HDFS_BASE}/dwd"
    ADS_DIR = f"{HDFS_BASE}/ads"
    MODEL_DIR = f"{HDFS_BASE}/model"
    EVAL_DIR = OUT_DIR / "eval"
else:
    LOCAL_DATA = PROJECT_DIR / "localRunOutput"
    RAW_CSV = str(PROJECT_DIR / "rawDatasets" / "douyinSource" / "douyin_dataset.csv")
    DWD_DIR = str(LOCAL_DATA / "dwd")
    ADS_DIR = str(LOCAL_DATA / "ads")
    MODEL_DIR = str(LOCAL_DATA / "model")
    EVAL_DIR = LOCAL_DATA / "eval"

DWD_BEHAVIOR = f"{DWD_DIR}/behavior_wide"
DWD_USER_PROFILE = f"{DWD_DIR}/user_profile"
DWD_ITEM_STATS = f"{DWD_DIR}/item_stats"

# ---------- Spark ----------
# 集群单节点 1 核 / 2-3G 内存，压低资源占用
SPARK_MASTER = os.environ.get("SPARK_MASTER", "local[1]")
DRIVER_MEMORY = "1200m"
SHUFFLE_PARTITIONS = 4

# ---------- 数据口径 ----------
TREND_START_DATE = "2019-10-01"          # 采样不均，趋势分析只用该日期之后
PREDICT_SPLIT_DATE = "2019-10-27"        # 预测任务的时间切分点
ALS_MIN_USER_INTERACTIONS = 5            # 参与 ALS 评估的最少交互数
ALS_MIN_ITEM_INTERACTIONS = 5            # 候选集：训练集中曝光不足的视频不推荐

# ---------- 模型参数 ----------
# tune_als.py 实验结论：rank=16 / reg=0.1 / alpha=20 最优
ALS_PARAMS = dict(
    rank=16,
    regParam=0.1,
    alpha=20.0,
    maxIter=12,
    nonnegative=True,
)
ALS_FUSION_W = 0.4                       # 混合推荐中 ALS 分数权重（fuse_als.py 实验最优）
KMEANS_FEATURES = ["log_views", "log_days", "night_ratio"]

TOP_N = 10
CANDIDATE_N = 30                         # ALS 召回候选数（内存有限，压小）

GBT_PARAMS = dict(maxIter=20, maxDepth=5, stepSize=0.1)


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
