import argparse
import json
import math
from typing import List, Tuple

import numpy as np
from pyspark.ml.feature import HashingTF, IDF
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window


def _tokenize(col: F.Column) -> F.Column:
    normalized = F.lower(F.regexp_replace(col, r"[^\p{L}\p{Nd}]+", " "))
    tokens = F.split(normalized, r"\s+")
    return F.filter(tokens, lambda x: x != "")


def _cosine_sparse(v1, v2) -> float:
    if v1 is None or v2 is None:
        return 0.0
    if hasattr(v1, "indices") and hasattr(v2, "indices"):
        i1 = v1.indices
        x1 = v1.values
        i2 = v2.indices
        x2 = v2.values
        p1 = 0
        p2 = 0
        dot = 0.0
        while p1 < len(i1) and p2 < len(i2):
            a = i1[p1]
            b = i2[p2]
            if a == b:
                dot += float(x1[p1]) * float(x2[p2])
                p1 += 1
                p2 += 1
            elif a < b:
                p1 += 1
            else:
                p2 += 1
        n1 = float(v1.norm(2))
        n2 = float(v2.norm(2))
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        return dot / (n1 * n2)
    a1 = np.asarray(v1, dtype=np.float32)
    a2 = np.asarray(v2, dtype=np.float32)
    n1 = float(np.linalg.norm(a1))
    n2 = float(np.linalg.norm(a2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(a1, a2) / (n1 * n2))


def _build_features(cos: float, q_len: int, d_len: int) -> List[float]:
    q_len = int(q_len or 0)
    d_len = int(d_len or 0)
    return [
        float(cos),
        float(q_len),
        float(d_len),
        float(q_len) / float(max(1, d_len)),
        float(d_len) / float(max(1, q_len)),
        float(min(q_len, d_len)),
    ]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _train_mlp_binary(
    x: np.ndarray,
    y: np.ndarray,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n, d = x.shape

    w1 = rng.normal(0.0, 0.05, size=(d, hidden_dim)).astype(np.float32)
    b1 = np.zeros((hidden_dim,), dtype=np.float32)
    w2 = rng.normal(0.0, 0.05, size=(hidden_dim, 1)).astype(np.float32)
    b2 = np.zeros((1,), dtype=np.float32)

    mw1 = np.zeros_like(w1)
    mb1 = np.zeros_like(b1)
    mw2 = np.zeros_like(w2)
    mb2 = np.zeros_like(b2)
    vw1 = np.zeros_like(w1)
    vb1 = np.zeros_like(b1)
    vw2 = np.zeros_like(w2)
    vb2 = np.zeros_like(b2)

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    step = 0

    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            step += 1
            batch_idx = idx[start : start + batch_size]
            xb = x[batch_idx]
            yb = y[batch_idx].reshape(-1, 1)

            hpre = xb @ w1 + b1
            h = np.maximum(hpre, 0.0)
            logits = h @ w2 + b2
            p = _sigmoid(logits)

            dlogits = (p - yb) / float(len(batch_idx))
            gw2 = h.T @ dlogits
            gb2 = np.sum(dlogits, axis=0)
            dh = dlogits @ w2.T
            dhpre = dh * (hpre > 0.0)
            gw1 = xb.T @ dhpre
            gb1 = np.sum(dhpre, axis=0)

            mw1 = beta1 * mw1 + (1.0 - beta1) * gw1
            mb1 = beta1 * mb1 + (1.0 - beta1) * gb1
            mw2 = beta1 * mw2 + (1.0 - beta1) * gw2
            mb2 = beta1 * mb2 + (1.0 - beta1) * gb2

            vw1 = beta2 * vw1 + (1.0 - beta2) * (gw1 * gw1)
            vb1 = beta2 * vb1 + (1.0 - beta2) * (gb1 * gb1)
            vw2 = beta2 * vw2 + (1.0 - beta2) * (gw2 * gw2)
            vb2 = beta2 * vb2 + (1.0 - beta2) * (gb2 * gb2)

            mw1h = mw1 / (1.0 - beta1**step)
            mb1h = mb1 / (1.0 - beta1**step)
            mw2h = mw2 / (1.0 - beta1**step)
            mb2h = mb2 / (1.0 - beta1**step)
            vw1h = vw1 / (1.0 - beta2**step)
            vb1h = vb1 / (1.0 - beta2**step)
            vw2h = vw2 / (1.0 - beta2**step)
            vb2h = vb2 / (1.0 - beta2**step)

            w1 -= lr * mw1h / (np.sqrt(vw1h) + eps)
            b1 -= lr * mb1h / (np.sqrt(vb1h) + eps)
            w2 -= lr * mw2h / (np.sqrt(vw2h) + eps)
            b2 -= lr * mb2h / (np.sqrt(vb2h) + eps)

    return {
        "type": "mlp_relu_sigmoid",
        "input_dim": int(d),
        "hidden_dim": int(hidden_dim),
        "w1": w1.tolist(),
        "b1": b1.tolist(),
        "w2": w2.reshape(-1).tolist(),
        "b2": float(b2[0]),
        "feature_schema": [
            "cosine_tfidf",
            "q_len",
            "d_len",
            "q_len_over_d_len",
            "d_len_over_q_len",
            "min_len",
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--format", default="csv", choices=["json", "parquet", "csv"])
    p.add_argument("--id-col", default="id")
    p.add_argument("--title-col", default="title")
    p.add_argument("--text-col", default="text")
    p.add_argument("--num-features", type=int, default=262144)
    p.add_argument("--min-text-tokens", type=int, default=30)
    p.add_argument("--train-sample", type=int, default=200000)
    p.add_argument("--hidden-dim", type=int, default=16)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-index", required=True)
    p.add_argument("--out-idf", required=True)
    p.add_argument("--out-mlp-json", required=True)
    args = p.parse_args()

    spark = SparkSession.builder.appName("lenta-prepare-train").getOrCreate()

    if args.format == "json":
        raw = spark.read.json(args.input)
    elif args.format == "csv":
        raw = spark.read.csv(args.input, header=True, inferSchema=False)
    else:
        raw = spark.read.parquet(args.input)

    df0 = raw.select(
        F.col(args.id_col).cast("string").alias("doc_id"),
        F.col(args.title_col).cast("string").alias("title"),
        F.col(args.text_col).cast("string").alias("text"),
    ).na.drop(subset=["doc_id", "title", "text"])

    df1 = (
        df0.withColumn("title_tokens", _tokenize(F.col("title")))
        .withColumn("text_tokens", _tokenize(F.col("text")))
        .withColumn("q_len", F.size(F.col("title_tokens")))
        .withColumn("d_len", F.size(F.col("text_tokens")))
        .filter(F.col("d_len") >= F.lit(args.min_text_tokens))
        .filter(F.col("q_len") >= F.lit(2))
    )

    hashing_title = HashingTF(inputCol="title_tokens", outputCol="title_tf", numFeatures=args.num_features)
    hashing_text = HashingTF(inputCol="text_tokens", outputCol="text_tf", numFeatures=args.num_features)
    df2 = hashing_title.transform(hashing_text.transform(df1))

    idf = IDF(inputCol="text_tf", outputCol="text_tfidf")
    idf_model = idf.fit(df2)
    idf_model.write().overwrite().save(args.out_idf)

    df3 = idf_model.transform(df2)
    try:
        idf_model_title = idf_model.copy({}).setInputCol("title_tf").setOutputCol("title_tfidf")
        df4 = idf_model_title.transform(df3)
    except Exception:
        idf_title = IDF(inputCol="title_tf", outputCol="title_tfidf")
        idf_title_model = idf_title.fit(df3)
        df4 = idf_title_model.transform(df3)

    df_index = df4.select("doc_id", "title", "text", "text_tfidf", "d_len").withColumn(
        "text_norm", F.udf(lambda v: float(v.norm(2)) if v is not None else 0.0, "double")(F.col("text_tfidf"))
    )
    df_index.write.mode("overwrite").parquet(args.out_index)

    cosine_udf = F.udf(_cosine_sparse, "double")
    df_sample = df4.select(
        "doc_id",
        "title_tfidf",
        "text_tfidf",
        "q_len",
        "d_len",
    ).orderBy(F.rand(args.seed)).limit(args.train_sample)

    w = Window.orderBy(F.monotonically_increasing_id())
    df_left = df_sample.withColumn("rn", F.row_number().over(w))
    df_right = (
        df_sample.select(F.col("text_tfidf").alias("neg_text_tfidf"), F.col("d_len").alias("neg_d_len"))
        .orderBy(F.rand(args.seed + 1))
        .withColumn("rn", F.row_number().over(w))
    )
    df_neg = df_left.join(df_right, on="rn").select(
        df_left["title_tfidf"].alias("q_tfidf"),
        df_right["neg_text_tfidf"].alias("d_tfidf"),
        df_left["q_len"].alias("q_len"),
        df_right["neg_d_len"].alias("d_len"),
        F.lit(0).alias("label"),
    )
    df_pos = df_left.select(
        F.col("title_tfidf").alias("q_tfidf"),
        F.col("text_tfidf").alias("d_tfidf"),
        F.col("q_len"),
        F.col("d_len"),
        F.lit(1).alias("label"),
    )

    df_pairs = df_pos.unionByName(df_neg).withColumn("cos", cosine_udf(F.col("q_tfidf"), F.col("d_tfidf")))
    df_pairs = df_pairs.select("cos", "q_len", "d_len", "label")

    rows = df_pairs.collect()
    x = np.asarray([_build_features(r["cos"], r["q_len"], r["d_len"]) for r in rows], dtype=np.float32)
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)

    mlp = _train_mlp_binary(
        x=x,
        y=y,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    mlp["hashing"] = {"num_features": int(args.num_features)}

    payload = json.dumps(mlp, ensure_ascii=False)
    spark.sparkContext.parallelize([payload], 1).saveAsTextFile(args.out_mlp_json)

    spark.stop()


if __name__ == "__main__":
    main()
