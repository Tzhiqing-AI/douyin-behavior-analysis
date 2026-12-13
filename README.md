# 抖音短视频推荐与用户行为分析系统

基于 Hadoop + Spark 的短视频用户行为分析平台，覆盖**行为统计、用户分群、个性化推荐、行为预测**与**任务监控**五个模块，全部指标来自三节点集群的真实运行结果。

## 系统截图

![行为总览](docs/screenshots/01-overview.jpg)

| 用户分群 | 个性化推荐 |
|---|---|
| ![用户分群](docs/screenshots/02-cluster.jpg) | ![个性化推荐](docs/screenshots/03-recommend.jpg) |

| 行为预测（含实时推理） | 模型与任务监控 |
|---|---|
| ![行为预测](docs/screenshots/04-predict.jpg) | ![模型监控](docs/screenshots/05-monitor.jpg) |

## 核心指标

| 项目 | 结果 |
|---|---|
| 数据规模 | 1,737,293 条行为 / 59,232 用户 / 449,472 视频 / 40 天 |
| 交互矩阵密度 | 0.0065% |
| 推荐 Recall@10 | 融合方案 **1.36%**（热门基线 1.33%，纯 ALS 0.95%） |
| 用户分群 | KMeans k=3，轮廓系数 **0.6669** |
| 点赞预测 | SVM 0.7681 / **GBT 0.8582**（AUC） |
| 完播预测 | SVM 0.6756 / GBT 0.6696（AUC） |
| 在线推理 | 单次 **0.05 ms**，与 Spark 结果误差 **1.9e-16** |

## 系统架构

```text
┌──────────────────────────────────────────────┐
│  展示层  HTML + ECharts（5 个页面、12 张图表） │
└───────────────────┬──────────────────────────┘
                    │ HTTP / JSON（只读）
┌───────────────────┴──────────────────────────┐
│  服务层  FastAPI（15 个接口 + 实时预测）       │
└───────────────────┬──────────────────────────┘
                    │ SQL
┌───────────────────┴──────────────────────────┐
│  结果层  SQLite（11 张预计算表）               │
└───────────────────┬──────────────────────────┘
                    │ 离线写入
┌───────────────────┴──────────────────────────┐
│  计算层  Spark 3.5（SQL + MLlib）              │
│  ETL / 统计 / ALS / KMeans / SVM / GBT        │
└───────────────────┬──────────────────────────┘
                    │ 读写
┌───────────────────┴──────────────────────────┐
│  存储层  HDFS 3.3.6（三节点，副本数 3）        │
└──────────────────────────────────────────────┘
```

设计原则是**离线算、在线查**：所有统计与训练在集群离线完成，页面查询不触发任何 Spark 任务，保证演示稳定。

## 技术栈

| 层次 | 技术 |
|---|---|
| 分布式存储 | Hadoop HDFS 3.3.6（3 节点） |
| 批计算 | Spark 3.5.0（Spark SQL + MLlib） |
| 算法 | ALS 隐式反馈协同过滤、KMeans、线性 SVM、GBT |
| 服务端 | FastAPI + Uvicorn |
| 结果库 | SQLite |
| 前端 | 原生 HTML + ECharts 5 |
| 环境 | Java 8 / Python 3.11 |

## 目录结构

```text
team-work/
├── commonUtils/          # 公共配置、Spark 会话、任务日志
├── pipelineJobs/         # 集群作业
│   ├── etl_dwd.py        # 清洗 → Parquet 宽表
│   ├── job_stats.py      # 统计 → 7 张 ADS 表
│   ├── job_als.py        # 推荐训练与评估
│   ├── job_kmeans.py     # 用户分群
│   ├── job_predict.py    # SVM / GBT 预测对比
│   ├── job_export.py     # 结果导出为 CSV
│   ├── job_export_model.py # GBT 决策树导出
│   └── run_all.sh        # 一键跑全链路
├── modelExperiments/     # ALS 参数搜索与融合实验
├── webService/           # FastAPI 服务、SQLite 构建、模型校验
├── frontendUi/           # 单页前端（index.html + echarts）
├── designDocs/           # 设计文档
├── 报告/                  # 课程报告与截图
└── 启动系统.bat           # 一键启动 Web 服务
```

## 快速开始

### 1. 集群端：跑全链路

```bash
# 上传数据与代码后
hdfs dfs -mkdir -p /data/douyin/raw
hdfs dfs -put -f douyin_dataset.csv /data/douyin/raw/

cd pipelineJobs && bash run_all.sh
```

脚本依次执行 7 个作业，结果输出到 `export/`（CSV + 指标 JSON）。

### 2. 本地端：建库并启动服务

```powershell
# 取回结果
scp "root@<namenode>:/root/bigdata/export/*" ./resultExports/

# 建 SQLite 结果库
python -m webService.build_sqlite

# 启动服务（或直接双击 启动系统.bat）
python -m uvicorn webService.api:app --host 127.0.0.1 --port 8000
```

访问 <http://127.0.0.1:8000>。

### 3. 模型一致性校验（可选）

```powershell
python -m webService.verify_model
```

对比本地决策树推理与 Spark 原生输出，期望误差小于 `1e-6`（实测 `1.9e-16`）。

## 实验要点

### 推荐：为什么用融合而不是纯 ALS

数据交互密度仅 0.0065%，61.8% 的视频只出现一次，ALS 学不到可靠的物品因子，纯 ALS（0.95%）反而低于热门基线（1.33%）。按 `w=0.4` 融合 ALS 与热门候选后达到 1.36%，覆盖率从 0.03% 提升到 1.15%。

### 预测：为什么 GBT 只在点赞任务上占优

点赞正类仅 0.96%，用户历史偏好与视频热度存在非线性交互，树模型优势明显（0.8582 vs 0.7681）；完播主要由曝光量决定，接近线性，SVM 与 GBT 基本持平。

### 在线推理：Spark GBT 的加权求和

Spark 的 GBT 并非把各树输出直接相加：**第 1 棵树权重为 1.0，其余树的权重等于学习率（0.1）**。修正后本地复现误差从 0.63 降至 `1e-16` 量级，使单次推理耗时从秒级降到 0.05 ms。

## 数据说明

原始数据集（143 MB）未随仓库提供，请自行放置到 `rawDatasets/douyinSource/douyin_dataset.csv`。

数据存在以下限制，报告中有详细分析：

- 采样不均：9 月下旬日交互量仅为 10 月的百分之一
- 严重长尾：Top 1% 视频占 31.7% 交互
- 城市字段为编码，无名称映射
- 渠道分布失衡（channel=0 占 98.5%）
- 无视频标题、分区等内容字段，不做内容理解类任务

## 许可

本项目为课程设计作品，仅供学习交流。
