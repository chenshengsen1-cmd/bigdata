
import argparse
import json

import numpy as np
from pyspark.sql import SparkSession, functions as F


def _sparse_to_dict(v):
    """将 PySpark SparseVector 转为可 JSON 序列化的字典"""
    if v is None:
        return None
    if hasattr(v, "indices"):
        indices = v.indices.tolist()
        values = [float(x) for x in v.values]
        norm = float(v.norm(2))
    else:
        arr = np.asarray(v, dtype=np.float64)
        nz = arr.nonzero()[0]
        indices = nz.tolist()
        values = [float(arr[i]) for i in nz]
        norm = float(np.linalg.norm(arr))
    return {
        "indices": indices,
        "values": values,
        "norm": norm,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True, help="HDFS 上的 Parquet 索引路径")
    p.add_argument("--output", required=True, help="导出的 JSONL 文本输出路径")
    args = p.parse_args()

    spark = SparkSession.builder.appName("export-index").getOrCreate()

    df = spark.read.parquet(args.index).select(
        "doc_id", "title", "text_tfidf", "d_len"
    )

    # 转为 JSON 行，过滤空行
    json_rdd = (
        df.rdd
        .map(lambda row: _row_to_json(row))
        .filter(lambda x: x is not None)
    )

    json_rdd.saveAsTextFile(args.output)

    spark.stop()
    print(f"[完成] 索引已导出到: {args.output}")


def _row_to_json(row):
    """将一行 DataFrame 转为 JSON 字符串"""
    tfidf_dict = _sparse_to_dict(row["text_tfidf"])
    if tfidf_dict is None:
        return None
    tfidf_dict["doc_id"] = str(row["doc_id"])
    tfidf_dict["title"] = str(row["title"])
    tfidf_dict["d_len"] = int(row["d_len"] or 0)
    return json.dumps(tfidf_dict, ensure_ascii=False)


if __name__ == "__main__":
    main()
