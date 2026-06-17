
set -e

QUERY="$1"
if [ -z "$QUERY" ]; then
    echo "用法: bash run_search.sh <查询词>"
    echo "示例: bash run_search.sh \"Путин\""
    exit 1
fi

# ========== 配置（根据你的环境修改） ==========
HDFS_BASE="hdfs://localhost:9000/user/guest/ChenShengsen"
INDEX_PARQUET="${HDFS_BASE}/lenta_index"
IDF_MODEL="${HDFS_BASE}/lenta_idf"
MLP_HDFS="${HDFS_BASE}/mlp_weights.json"
INDEX_JSONL="${HDFS_BASE}/lenta_index_jsonl"
QUERY_VECTOR_HDFS="${HDFS_BASE}/query_vector"
SEARCH_OUTPUT="${HDFS_BASE}/search_result_$(date +%Y%m%d_%H%M%S)"

# 脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "============================================"
echo "  Lenta 俄语新闻搜索 (Hadoop Streaming)"
echo "  查询词: $QUERY"
echo "============================================"

# ========== Step 1: 索引导出（仅首次） ==========
echo ""
echo "[Step 1/4] 检查索引 JSONL..."
if hdfs dfs -test -d "$INDEX_JSONL" 2>/dev/null; then
    echo "  -> 已存在，跳过导出"
else
    echo "  -> 正在导出 Parquet -> JSONL..."
    spark-submit --master local[*] --executor-memory 4g \
        "${SCRIPT_DIR}/export_index.py" \
        --index "$INDEX_PARQUET" \
        --output "$INDEX_JSONL"
    echo "  -> 导出完成"
fi

# ========== Step 2: 查询向量 ==========
echo ""
echo "[Step 2/4] 计算查询 TF-IDF 向量..."
# 将查询词写入临时文件（避免俄语命令行编码问题）
echo -n "$QUERY" > ./query_text.txt
hdfs dfs -rm -r -f "$QUERY_VECTOR_HDFS" 2>/dev/null
spark-submit --master local[*] --executor-memory 4g \
    "${SCRIPT_DIR}/prepare_query.py" \
    --idf "$IDF_MODEL" \
    --query-file ./query_text.txt \
    --output "$QUERY_VECTOR_HDFS"

# ========== Step 3: 下载缓存文件 ==========
echo ""
echo "[Step 3/4] 下载分布式缓存文件..."
hdfs dfs -getmerge "$QUERY_VECTOR_HDFS" ./query_vector.json
hdfs dfs -getmerge "$MLP_HDFS" ./mlp_weights.json
echo "  -> query_vector.json ($(wc -c < query_vector.json) bytes)"
echo "  -> mlp_weights.json  ($(wc -c < mlp_weights.json) bytes)"

# ========== Step 4: Hadoop Streaming ==========
echo ""
echo "[Step 4/4] Hadoop Streaming 检索..."
hdfs dfs -rm -r -f "$SEARCH_OUTPUT" 2>/dev/null

# 查找 hadoop-streaming jar
HADOOP_STREAMING_JAR=""
if [ -n "$HADOOP_HOME" ]; then
    HADOOP_STREAMING_JAR=$(find "$HADOOP_HOME/share/hadoop/tools/lib/" -maxdepth 1 -name "hadoop-streaming-*.jar" 2>/dev/null | head -1)
fi
if [ -z "$HADOOP_STREAMING_JAR" ]; then
    for candidate in \
        /usr/lib/hadoop/tools/lib/hadoop-streaming-*.jar \
        /opt/hadoop/share/hadoop/tools/lib/hadoop-streaming-*.jar \
        /usr/local/hadoop/share/hadoop/tools/lib/hadoop-streaming-*.jar; do
        HADOOP_STREAMING_JAR=$(ls $candidate 2>/dev/null | head -1)
        [ -n "$HADOOP_STREAMING_JAR" ] && break
    done
fi
if [ -z "$HADOOP_STREAMING_JAR" ]; then
    echo "错误: 找不到 hadoop-streaming jar"
    echo "请设置 HADOOP_HOME 环境变量"
    exit 1
fi
echo "  -> Streaming jar: $HADOOP_STREAMING_JAR"

hadoop jar "$HADOOP_STREAMING_JAR" \
    -D mapreduce.job.name="Lenta Search: $QUERY" \
    -D mapreduce.map.memory.mb=2048 \
    -D mapreduce.reduce.memory.mb=2048 \
    -files "./query_vector.json,./mlp_weights.json,${SCRIPT_DIR}/mapper_search.py,${SCRIPT_DIR}/reducer_search.py" \
    -input "$INDEX_JSONL" \
    -output "$SEARCH_OUTPUT" \
    -mapper "python3 mapper_search.py" \
    -reducer "python3 reducer_search.py" \
    -numReduceTasks 1

# ========== 结果 ==========
echo ""
echo "============================================"
echo "  Top-10 搜索结果"
echo "============================================"
echo ""
hdfs dfs -cat "$SEARCH_OUTPUT/part-*" 2>/dev/null
echo ""
echo "输出路径: $SEARCH_OUTPUT"

# 清理本地缓存
rm -f ./query_vector.json ./mlp_weights.json ./query_text.txt
