
import argparse
import json

import numpy as np
from pyspark.ml.feature import HashingTF, IDFModel
from pyspark.sql import SparkSession, functions as F


def _tokenize(col: F.Column) -> F.Column:
    """文本预处理：去标点 → 小写 → 切词 → 去空"""
    normalized = F.lower(F.regexp_replace(col, r"[^\p{L}\p{Nd}]+", " "))
    tokens = F.split(normalized, r"\s+")
    return F.filter(tokens, lambda x: x != "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--idf", required=True, help="HDFS 上的 IDF 模型路径")
    p.add_argument("--query", default="", help="搜索查询词（与 --query-file 二选一）")
    p.add_argument("--query-file", default="", help="查询词文件路径（UTF-8，避免命令行编码问题）")
    p.add_argument("--output", required=True, help="输出查询向量的 HDFS 路径")
    args = p.parse_args()

    # 读取查询词：优先从文件读取（解决俄语命令行编码问题）
    if args.query_file:
        with open(args.query_file, "r", encoding="utf-8") as f:
            query_text = f.read().strip()
    else:
        query_text = args.query.strip()

    if not query_text:
        raise SystemExit("错误：查询词为空，请用 --query 或 --query-file 指定")

    spark = SparkSession.builder.appName("prepare-query").getOrCreate()

    # 1. 加载 IDF 模型
    idf_model = IDFModel.load(args.idf)
    num_features = int(idf_model.idf.size)
    print(f"[信息] IDF 模型已加载, 维度 = {num_features}")

    # 2. Tokenize + HashingTF
    q_df = spark.createDataFrame([(query_text,)], ["query"])
    q_df = q_df.withColumn("tokens", _tokenize(F.col("query")))
    q_df = q_df.withColumn("q_len", F.size(F.col("tokens")))

    # 调试：确认 tokenize 成功
    row_debug = q_df.select("query", "tokens", "q_len").first()
    print(f"[调试] query={row_debug['query'][:30]}, q_len={row_debug['q_len']}")

    hashing = HashingTF(
        inputCol="tokens", outputCol="tf", numFeatures=num_features
    )
    q_df = hashing.transform(q_df)

    # 3. IDF 变换 — 直接重命名列名以匹配 IDF 模型的默认输入
    #    train_ranker.py 训练时 inputCol="text_tf", outputCol="text_tfidf"
    q_df = q_df.withColumnRenamed("tf", "text_tf")
    q_df = idf_model.transform(q_df)
    q_df = q_df.withColumnRenamed("text_tfidf", "tfidf")

    # 调试：确认 IDF 变换后列还在
    print(f"[调试] 变换后列名: {q_df.columns}")

    q_row = q_df.select("tfidf", "q_len").first()
    query_tfidf = q_row["tfidf"]
    q_len = int(q_row["q_len"] or 0)
    print(f"[信息] 查询词数 = {q_len}")

    # 4. 序列化为 JSON
    if query_tfidf is not None:
        if hasattr(query_tfidf, "indices"):
            # SparseVector
            indices = query_tfidf.indices.tolist()
            values = [float(v) for v in query_tfidf.values]
            query_norm = float(query_tfidf.norm(2))
        else:
            # 密集向量
            arr = np.asarray(query_tfidf, dtype=np.float64)
            nz = arr.nonzero()[0]
            indices = nz.tolist()
            values = [float(arr[i]) for i in nz]
            query_norm = float(np.linalg.norm(arr))
    else:
        indices, values, query_norm = [], [], 0.0

    result = {
        "indices": indices,
        "values": values,
        "norm": query_norm,
        "q_len": q_len,
        "num_features": num_features,
    }

    # 5. 写入 HDFS（单文件）
    payload = json.dumps(result, ensure_ascii=False)
    spark.sparkContext.parallelize([payload], 1).saveAsTextFile(args.output)

    print(f"[完成] 查询向量已保存到: {args.output}")
    print(f"  非零维度: {len(indices)}, 范数: {query_norm:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
