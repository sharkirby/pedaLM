#!/usr/bin/env python3
"""Build apples-to-apples w/o Pedal Isolated CoT packed dataset from packed_qwen06b_v6_sp."""
import json, re, sys
from pathlib import Path

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
import sp_dsl

SRC = Path("/data/local/guitar_oia_train/dataset/packed_qwen06b_v6_sp")
DST = Path("/data/local/guitar_oia_train/dataset/packed_qwen06b_v6_sp_nocot")
DST.mkdir(parents=True, exist_ok=True)

OLD_LINE = "先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、信号流分工与关键旋钮权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI）。"
NEW_LINE = "直接输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI），不需要输出思考过程。"

for sp in ("train", "val", "test"):
    rows = [json.loads(l) for l in (SRC / f"{sp}.jsonl").open(encoding="utf-8") if l.strip()]
    out = []
    for r in rows:
        msgs = []
        for m in r["messages"]:
            if m["role"] == "system":
                c = m["content"].replace(OLD_LINE, NEW_LINE)
                assert NEW_LINE in c, "System prompt replacement failed"
                msgs.append({"role": "system", "content": c})
            elif m["role"] == "assistant":
                c = re.sub(r"<think>.*?</think>\s*", "", m["content"], flags=re.S).strip()
                dag, err = sp_dsl.extract_board_from_text(c)
                assert dag is not None, f"Parse fail after stripping think on {r['id']}: {err}"
                msgs.append({"role": "assistant", "content": c})
            else:
                msgs.append(m)
        nr = dict(r)
        nr["messages"] = msgs
        out.append(nr)
    (DST / f"{sp}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"Built {sp} nocot pack: {len(out)} rows -> {DST / f'{sp}.jsonl'}")
