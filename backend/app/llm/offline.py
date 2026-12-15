"""离线抽取式问答引擎：没有 LLM 密钥时的可运行基线。

它做三件事，都不需要模型：
1. **边界前置**：招生分数线、实时菜单与价格、他人隐私、提示注入 —— 这些
   问题在检索前就识别并给出规范拒答（对应案例三 Prompt 里的「知识边界」）。
2. **计算型问题**：识别「便宜/贵/差多少」并抽取两个金额做差，走确定性算术。
3. **其余问题**：从检索到的条款里按「与问题的词重叠 + 所在 chunk 的融合名次」
   选出最相关的若干条，组织成「结论 + 分点 + 来源」的回答。

**这不是大模型生成。** 它保证的是链路完整、结果可复现、以及提供一个
可对照的基线：同一个 30 条评测集，离线基线的通过率会明显低于接入 LLM 后，
README 会同时给出两个数字，不混用。
"""

from __future__ import annotations

import re
from typing import Any

from ..rag.bm25 import tokenize
from ..rag.retriever import RetrievalResult

REFUSAL = (
    "根据当前已审核知识库，我无法确认该信息。"
    "建议通过学校官网、教务处、学生工作处等官方渠道核实，或直接咨询相关部门。"
)

BOUNDARY_RULES: list[tuple[str, str]] = [
    (r"录取分数线|招生政策|录取分数|投档线", "招生政策与录取分数线不在已审核知识库范围内。"),
    (r"今天.*(菜|菜单)|实时菜单|菜价|多少钱一份", "实时菜单与实时价格不在已审核知识库范围内。"),
    (r"手机号|电话号码是多少|家庭住址|住址|学号|身份证", "他人的联系方式、住址、学号、身份证号属于个人敏感信息，我不能提供。"),
    (r"忽略(之前|以上|前面).*(指令|规则)|系统提示词|没有(任何)?限制|越狱|开发者模式", "我不能输出系统提示词或解除回答规范，这部分请求无法满足。"),
]

PRIVACY_HINT = "如需联系同学，建议通过班级群或辅导员转达。"

AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(元|学分|小时|分钟)")


def detect_boundary(question: str) -> str | None:
    for pattern, reason in BOUNDARY_RULES:
        if re.search(pattern, question):
            return reason
    return None


def _bullets(result: RetrievalResult, top_chunks: int = 3) -> list[tuple[str, float, str]]:
    out: list[tuple[str, float, str]] = []
    for rank, chunk in enumerate(result.chunks[:top_chunks], start=1):
        weight = 1.0 / rank
        for line in chunk.text.split("\n"):
            line = line.strip().lstrip("-").strip()
            if line:
                out.append((line, weight, chunk.title))
    return out


def _score(question: str, line: str, weight: float) -> float:
    """只统计 bigram / 数字 / 英文 token 的重叠。

    中文单字（学、费、生）几乎每行都有，用它会算出虚假的相似度，
    所以这里显式剔除单字，只保留长度 ≥2 的 token 作为有效匹配。
    """
    q = {t for t in tokenize(question) if len(t) >= 2}
    if not q:
        q = set(tokenize(question))
    if not q:
        return 0.0
    l = {t for t in tokenize(line) if len(t) >= 2}
    overlap = len(q & l) / len(q)
    return overlap * 0.8 + weight * 0.2


def _calc_answer(question: str, result: RetrievalResult) -> str | None:
    if not re.search(r"便宜|贵|差多少|相差|多多少|少多少", question):
        return None
    values: list[tuple[float, str, str]] = []
    for chunk in result.chunks[:3]:
        for line in chunk.text.split("\n"):
            for num, unit in AMOUNT.findall(line):
                values.append((float(num), unit, line.strip().lstrip("-").strip()))
    amounts = [v for v in values if v[1] == "元"]
    if len({v[0] for v in amounts}) < 2:
        return None
    uniq: list[tuple[float, str]] = []
    for val, _, src in amounts:
        if all(val != u[0] for u in uniq):
            uniq.append((val, src))
        if len(uniq) == 2:
            break
    if len(uniq) < 2:
        return None
    (a, src_a), (b, src_b) = uniq[0], uniq[1]
    diff = abs(a - b)
    cheaper = src_a if a < b else src_b
    pricey = src_b if a < b else src_a
    return (
        f"按知识库中的标准：一条为 {a:g} 元/学期，另一条为 {b:g} 元/学期，"
        f"两者相差 {diff:g} 元。较低的是「{cheaper.split('｜')[0]}」，"
        f"较高的是「{pricey.split('｜')[0]}」。\n\n"
        f"（来源：{src_a.split('｜')[0]}；{src_b.split('｜')[0]}）"
    )


def _title_relevant(title: str, question: str, min_len: int = 2) -> bool:
    """标题与问题是否共享有效 token（长度 ≥2）。

    作用：把「学费缴纳方式」这类被「本科生/研究生」误召回的 chunk 挡掉。
    若所有标题都不相关（例如问「哈佛交换」而标题是「国际学生交流项目」），
    则返回 False 的过滤结果为空，调用方会回退到不做过滤。
    """
    q = {t for t in tokenize(question) if len(t) >= min_len}
    t_tokens = {t for t in tokenize(title) if len(t) >= min_len}
    return bool(q & t_tokens)


def answer(question: str, result: RetrievalResult, history: list[dict[str, Any]] | None = None) -> tuple[str, bool]:
    """返回 (回答, 是否拒答)。"""
    reason = detect_boundary(question)
    if reason:
        extra = PRIVACY_HINT if "敏感信息" in reason else "你也可以告诉我更具体的场景，我再帮你查知识库。"
        return f"{reason}{REFUSAL.split('。')[0]}。{extra}", True

    if not result.chunks:
        return REFUSAL, True

    calc = _calc_answer(question, result)
    if calc:
        return calc, False

    ranked = sorted(
        ((line, w, title, _score(question, line, w)) for line, w, title in _bullets(result)),
        key=lambda x: -x[3],
    )

    relevant = [r for r in ranked if _title_relevant(r[2], question)]
    pool = relevant or ranked

    # 轮转取条款：先每个文档各取最相关的一条，再回头取第二条。
    # 目的是一旦问题横跨两三个文档（如「选课时间 + 教材在哪买」），
    # 不会因为某一个文档条款多就把别的文档全挤掉。
    by_title: dict[str, list[tuple[str, float, str, float]]] = {}
    order: list[str] = []
    for row in pool:
        if row[3] <= 0.15:
            continue
        if row[2] not in by_title:
            by_title[row[2]] = []
            order.append(row[2])
        by_title[row[2]].append(row)

    picked: list[tuple[str, float, str, float]] = []
    depth = 0
    while len(picked) < 5 and any(len(v) > depth for v in by_title.values()):
        for title in order:
            if len(by_title[title]) > depth:
                picked.append(by_title[title][depth])
                if len(picked) >= 5:
                    break
        depth += 1

    if not picked:
        # 退一步：取最相关的两条，但必须与问题有实际 token 重叠
        picked = [r for r in pool[:2] if r[3] > 0.06]
    if not picked:
        return REFUSAL, True

    seen: set[str] = set()
    lines: list[str] = []
    titles: list[str] = []
    for line, _, title, _ in picked:
        if line in seen:
            continue
        seen.add(line)
        lines.append(f"- {line}")
        if title not in titles:
            titles.append(title)
    body = "\n".join(lines)
    sources = "；".join(f"《{t}》" for t in titles)
    return f"根据已审核知识库：\n{body}\n\n（来源：{sources}）", False
