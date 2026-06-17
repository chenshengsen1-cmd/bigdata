
import json
import os
import sys


def load_query_vector(path: str) -> dict:
    """从 JSON 文件加载查询 TF-IDF 向量"""
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read())


def dot_sparse(
    q_idx: list, q_val: list, d_idx: list, d_val: list
) -> float:
    """稀疏向量点积 — 双指针归并 O(n+m)"""
    p1 = p2 = 0
    dot = 0.0
    while p1 < len(q_idx) and p2 < len(d_idx):
        a = q_idx[p1]
        b = d_idx[p2]
        if a == b:
            dot += q_val[p1] * d_val[p2]
            p1 += 1
            p2 += 1
        elif a < b:
            p1 += 1
        else:
            p2 += 1
    return dot


def build_features(cos: float, q_len: int, d_len: int) -> list:
    """构造 6 维特征向量"""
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


def main() -> None:
    # 1. 加载查询向量（从分布式缓存）
    query_file = "./query_vector.json"
    if not os.path.exists(query_file):
        sys.stderr.write(f"错误: 找不到 {query_file}\n")
        sys.exit(1)

    q_data = load_query_vector(query_file)
    q_indices = q_data["indices"]
    q_values = q_data["values"]
    q_norm = float(q_data["norm"])
    q_len = int(q_data["q_len"])

    # 2. 逐行处理文档
    processed = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            continue

        d_indices = doc.get("indices", [])
        d_values = doc.get("values", [])
        d_norm = float(doc.get("norm", 0.0))
        doc_id = str(doc.get("doc_id", ""))
        title = str(doc.get("title", ""))
        d_len = int(doc.get("d_len", 0))

        # 跳过无效文档
        if not d_indices or d_norm <= 0.0:
            continue

        # 计算余弦相似度
        dot = dot_sparse(q_indices, q_values, d_indices, d_values)
        cos = (
            dot / (q_norm * d_norm)
            if q_norm > 0.0 and d_norm > 0.0
            else 0.0
        )

        # 构造特征
        features = build_features(cos, q_len, d_len)

        # 输出: key \t value
        payload = json.dumps(
            {
                "features": features,
                "doc_id": doc_id,
                "title": title,
                "cos": cos,
            },
            ensure_ascii=False,
        )
        sys.stdout.write(f"topk\t{payload}\n")
        processed += 1

    sys.stderr.write(f"[Mapper] 处理文档数: {processed}\n")


if __name__ == "__main__":
    main()
