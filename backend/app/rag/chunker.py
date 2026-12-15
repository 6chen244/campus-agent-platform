"""递归切分：优先在段落/句子边界断开，保证一条校园规定不被切成两半。

参数（chunk_size=500 / overlap=80）来自案例三的知识形态：校园规定多为
30–60 字的短条款，500 字约覆盖 1–2 个完整小节的 5–10 条条款，正好是
「一次回答够用、又不至于把无关条款带进上下文」的粒度。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r"(?<=[。！？；!?;\n])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    index: int


def _units(text: str) -> list[str]:
    """切成句子级最小单元，保留标点与行边界。

    行边界必须保留：知识库里「- 条款」的换行本身就是结构信息，
    丢掉换行会让下游无法按条款抽取，也会让 BM25 的 token 序列失去分段。
    """
    parts: list[str] = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        local = [p for p in SENTENCE_END.split(block) if p.strip()]
        if not local:
            continue
        local[-1] = local[-1] + "\n"
        parts.extend(local)
    return parts


def split_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    units = _units(text)
    if not units:
        return []
    chunks: list[str] = []
    buf = ""
    for unit in units:
        if len(buf) + len(unit) <= size:
            buf += unit
            continue
        if buf:
            chunks.append(buf.strip())
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = tail + unit
        else:
            # 单句就超过 size：硬切
            chunks.append(unit[:size].strip())
            buf = unit[size - overlap :] if size > overlap else unit[size:]
        while len(buf) > size:
            chunks.append(buf[:size].strip())
            buf = buf[size - overlap :]
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def chunk_documents(docs: list[dict], size: int = 500, overlap: int = 80) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        for i, piece in enumerate(split_text(doc["content"], size, overlap)):
            out.append(
                Chunk(
                    chunk_id=f"{doc['id']}-c{i + 1}",
                    doc_id=doc["id"],
                    title=doc["title"],
                    category=doc["category"],
                    text=piece,
                    index=i,
                )
            )
    return out
