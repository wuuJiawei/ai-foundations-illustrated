"""运行教材算例，使用 Python 3.10 以上版本的标准库。"""
from collections import defaultdict
from math import exp, isclose, sqrt
from sys import argv


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cosine(a, b):
    norm_product = sqrt(dot(a, a) * dot(b, b))
    if norm_product == 0:
        raise ValueError("零向量的余弦相似度未定义")
    return dot(a, b) / norm_product


def softmax(scores, temperature=1.0):
    if temperature <= 0:
        raise ValueError("温度必须为正数")
    maximum = max(scores)
    numerators = [exp((x - maximum) / temperature) for x in scores]
    total = sum(numerators)
    return [x / total for x in numerators]


def descent(rate, steps=6):
    w = 1.0
    result = [w]
    for _ in range(steps):
        w -= rate * 2 * (w - 3)
        result.append(w)
    return result


def attention(query, keys, values):
    if len(keys) != len(values) or not keys or not query:
        raise ValueError("需要非空查询和成对的键值")
    scores = [dot(query, k) / sqrt(len(query)) for k in keys]
    weights = softmax(scores)
    return scores, weights, [dot(weights, col) for col in zip(*values, strict=True)]


def nucleus(probabilities, threshold):
    """要求输入已按降序排列且总和为一。"""
    if not 0 < threshold <= 1:
        raise ValueError("阈值范围为 (0, 1]")
    total = 0.0
    selected = []
    for prob in probabilities:
        selected.append(prob)
        total += prob
        if total >= threshold:
            break
    return [p / total for p in selected]


def quantize(weight, scale):
    code = max(-127, min(127, round(weight / scale)))
    return code, code * scale


def rrf(rankings, k=10):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def metrics(tp, fp, fn):
    """本实验约定分母为零时记 0。"""
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0
    return precision, recall, f1


def training_step(eta):
    # 两个可训练分数，真实类别为第一项。
    logits = [0.0, 0.0]
    previous = softmax(logits)
    gradient = [previous[0] - 1, previous[1]]
    updated = [z - eta * g for z, g in zip(logits, gradient)]
    return gradient, updated, softmax(updated)


def examples():
    q, a, b = [1, 0], [2, 2], [1, 0]
    assert dot(q, a) > dot(q, b) and cosine(q, a) < cosine(q, b)
    print("01.2  内积与余弦", [(dot(q, x), cosine(q, x)) for x in (a, b)])
    for t in (0.5, 1, 2):
        p = softmax([2, 1, 0], t)
        assert isclose(sum(p), 1.0) and p == softmax([102, 101, 100], t)
        print("02.4  温度", t, p)
    for rate in (0.25, 1, 1.1):
        path = descent(rate)
        assert isclose(path[-1], 3 - 2 * (1 - 2 * rate) ** 6)
        print("03.3  学习率", rate, path)
    result = attention(q, [[1, 0], [0, 1]], [[2, 0], [0, 4]])
    assert [round(x, 3) for x in result[-1]] == [1.34, 1.321]
    print("04.5  分数、权重、输出", result)
    probs = nucleus([0.5, 0.25, 0.15, 0.1], 0.8)
    assert len(probs) == 3 and isclose(probs[0], 5 / 9)
    print("05.5  核采样", probs)
    assert quantize(0.36, 0.1) == (4, 0.4)
    assert quantize(15, 0.1)[0] == 127
    print("06.5  舍入与截断", quantize(0.36, 0.1), quantize(15, 0.1))
    ranking = rrf(["AB", "BC"])
    assert [k for k, v in ranking] == list("BAC")
    print("08.4  融合排名", ranking)
    p, r, f = metrics(90, 45, 10)
    assert isclose(p, 2/3) and isclose(r, 0.9) and isclose(f, 180/235)
    print("11.1  精确率、召回率、F1", p, r, f)
    step = training_step(1)
    assert isclose(step[2][0], 0.73105858, abs_tol=1e-8)
    print("综合  梯度、新分数、新概率", step)


if __name__ == "__main__":
    if len(argv) == 3:
        q = list(map(float, argv[1:]))
        print("查询", q)
        for label, values in zip(["分数", "权重", "输出"],
                                 attention(q, [[1, 0], [0, 1]], [[2, 0], [0, 4]])):
            print(label, values)
    elif len(argv) == 1:
        examples()
    else:
        raise SystemExit("用法 python3 lab/experiments.py [q1 q2]")
