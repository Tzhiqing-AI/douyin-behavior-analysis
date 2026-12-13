#!/bin/bash
# 集群一键跑全链路：ETL -> 统计 -> ALS -> 分群 -> 预测 -> 导出
# 用法: cd /root/bigdata/code/pipelineJobs && bash run_all.sh
set -e
set -o pipefail

cd "$(dirname "$0")"
export RUN_ENV=cluster
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3

# 单节点 1 核 / 2-3G 内存：local[1] + 1200m 堆内存
# 内存充裕想跑 YARN 的话改成: --master yarn --num-executors 1 --executor-memory 1g --executor-cores 1
FLAGS="--master local[1] --driver-memory 1200m"

mkdir -p ../../output ../../export

for job in etl_dwd job_stats job_als job_kmeans job_predict job_export job_export_model; do
    echo ""
    echo "======================================================"
    echo ">>> 提交作业: $job  $(date '+%F %T')"
    echo "======================================================"
    # 完整日志存文件，屏幕只显示作业自己的 [打印] 行，便于实时观察
    spark-submit $FLAGS $job.py 2>&1 | tee ../../output/log_$job.txt | grep --line-buffered -E "^\[" || {
        echo "!!! 作业 $job 失败，完整日志: ../../output/log_$job.txt"
        exit 1
    }
    echo "<<< 作业 $job 完成  $(date '+%F %T')"
done

echo ""
echo "全部作业执行完毕"
echo "结果目录: /root/bigdata/export/（CSV+JSON） 与 /root/bigdata/output/（日志）"
ls -lh ../../export/
