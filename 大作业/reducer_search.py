

import heapq
import json
import os
import sys

import numpy as np


def load_mlp(path: str) -> dict:
    """从 JSON 文件加载 MLP 权重"""
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read())


def mlp_score(features: list, mlp: dict) -> float:
    """MLP 前向传播，返回 0~1 的相关性分数"""
    x = np.asarray(features, dtype=np.float32)
    w1 = np.asarray(mlp["w1"], dtype=np.float32)
    b1 = np.asarray(mlp["b1"], dtype=np.float32)
    w2 = np.asarray(mlp["w2"], dtype=np.float32)
    b2 = float(mlp["b2"])

    # 隐藏层 + ReLU
    h = x @ w1 + b1
    h = np.maximum(h, 0.0)

    # 输出层 + Sigmoid（clip 防溢出）
    logit = float(h @ w2 + b2)
    logit = max(-30.0, min(30.0, logit))
    return float(1.0 / (1.0 + np.exp(-logit)))


def main() -> None:
    # 1. 加载 MLP（从分布式缓存）
    mlp_file = "./mlp_weights.json"
    if not os.path.exists(mlp_file):
        sys.stderr.write(f"错误: 找不到 {mlp_file}\n")
        sys.exit(1)

    mlp = load_mlp(mlp_file)

    # 2. 用最小堆维护 Top-K
    topk = 10
    heap: list = []  # 元素: (score, doc_id, title, cos)
    total = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        # 解析: key \t value
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue

        try:
            data = json.loads(parts[1])
        except json.JSONDecodeError:
            continue

        features = data["features"]
        doc_id = data["doc_id"]
        title = data["title"]
        cos = data["cos"]

        # MLP 打分
        score = mlp_score(features, mlp)
        entry = (score, doc_id, title, cos)
        total += 1

        # Top-K 堆维护
        if len(heap) < topk:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)

    # 3. 按分数降序输出
    heap.sort(key=lambda x: x[0], reverse=True)
    for rank, (score, doc_id, title, cos) in enumerate(heap, start=1):
        result = {
            "rank": rank,
            "score": round(score, 6),
            "cosine": round(cos, 6),
            "doc_id": doc_id,
            "title": title,
        }
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")

    sys.stderr.write(f"[Reducer] 处理文档: {total}, 输出: {len(heap)}\n")


if __name__ == "__main__":
    main()
