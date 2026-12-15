#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把案例三 `prompt1.txt` 里的「已审核知识库」抽成独立文档。

背景：案例三把 60+ 条校园知识直接内联在 5227 字的 System Prompt 里，
每次请求都要把这些事实全部塞进上下文。本脚本把它们抽成一篇篇独立文档，
供 RAG 链路按需检索，Prompt 只保留角色、回答规范与边界。

用法：
    python scripts/extract_kb.py --source ../../案例三/prompt1.txt
产物：
    data/kb_docs/*.md        每节一篇，带 front-matter 风格的元信息行
    data/kb_docs/docs.json   结构化清单（id / category / title / content / line_count）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = BASE_DIR / "data" / "kb_docs"

H2 = re.compile(r"^##\s+([一二三四五六七八九十]+)、\s*(.+)$")
H3 = re.compile(r"^###\s+(.+)$")
BULLET = re.compile(r"^-\s+(.+)$")


def parse(text: str) -> list[dict]:
    start = text.find("# 已审核知识库")
    end = text.find("# 你的任务")
    if start < 0 or end < 0 or end <= start:
        raise SystemExit("未找到「已审核知识库」到「你的任务」区段，请检查源文件")

    section = text[start:end]
    docs: list[dict] = []
    category = ""
    title = ""
    bullets: list[str] = []

    def flush() -> None:
        nonlocal bullets, title
        if title and bullets:
            docs.append(
                {
                    "id": f"kb{len(docs) + 1:03d}",
                    "category": category,
                    "title": title,
                    "bullets": bullets,
                }
            )
        bullets = []

    for raw in section.splitlines():
        line = raw.strip()
        if not line:
            continue
        m2 = H2.match(line)
        if m2:
            flush()
            category = m2.group(2).strip()
            title = ""
            continue
        m3 = H3.match(line)
        if m3:
            flush()
            title = m3.group(1).strip()
            continue
        mb = BULLET.match(line)
        if mb and title:
            bullets.append(mb.group(1).strip())
    flush()
    return docs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(BASE_DIR.parent.parent / "案例三" / "prompt1.txt"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    source = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    text = source.read_text(encoding="utf-8")
    docs = parse(text)
    if not docs:
        raise SystemExit("解析结果为空")

    for old in out_dir.glob("*.md"):
        old.unlink()

    index: list[dict] = []
    for i, doc in enumerate(docs, start=1):
        slug = f"{i:02d}-{doc['title']}.md"
        content = "\n".join(f"- {b}" for b in doc["bullets"])
        md = (
            f"<!-- category: {doc['category']} -->\n"
            f"<!-- doc_id: {doc['id']} -->\n\n"
            f"# {doc['category']} · {doc['title']}\n\n"
            f"{content}\n"
        )
        (out_dir / slug).write_text(md, encoding="utf-8")
        index.append(
            {
                "id": doc["id"],
                "category": doc["category"],
                "title": doc["title"],
                "file": slug,
                "bullets": doc["bullets"],
                "content": content,
            }
        )

    (out_dir / "docs.json").write_text(
        json.dumps({"source": str(source), "count": len(index), "docs": index}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    total_bullets = sum(len(d["bullets"]) for d in index)
    print(f"抽取完成：{len(index)} 篇文档 / {total_bullets} 条知识 → {out_dir}")
    cats = {}
    for d in index:
        cats.setdefault(d["category"], 0)
        cats[d["category"]] += 1
    for cat, n in cats.items():
        print(f"  - {cat}: {n} 篇")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
