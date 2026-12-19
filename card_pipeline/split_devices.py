"""Device-level hold-out split for zero-shot card-reading evaluation.

Boards are re-assigned: any sample whose board contains a held-out device leaves training and goes to
the zero-shot pool (zs_*). Original val/test boards without held-out devices stay as in-distribution eval.

  python split_devices.py --search 4000 --seed 0
"""
import argparse
import collections
import json
import random
from pathlib import Path

from common import OUT, RAW_V5, engine, load_jsonl, v5_uris

QUOTA = {"guitar_amp": 2, "bass_amp": 1, "stompbox_drive": 6, "ambient_mod_fx": 6, "dynamics_eq_filter": 3}
BASS_AMPS = {"GxSVT", "GxVBassPreAmp"}


def board_uris(board):
    out = set()
    blocks = board.get("blocks") or [n for n in board.get("nodes", []) if n.get("kind", "fx") == "fx"]
    for b in blocks:
        try:
            out.add(engine().resolve(b.get("uri") or b["plugin"])["uri"])
        except KeyError:
            out.add(b.get("uri") or b["plugin"])
    return out


def load_all():
    rows = []
    for sp in ("train", "val", "test"):
        for r in load_jsonl(RAW_V5 / f"{sp}_single_turn.jsonl"):
            rows.append(("single", sp, r["sample_id"], board_uris(r["target_pedalboard_json"])))
        for r in load_jsonl(RAW_V5 / f"{sp}_multi_turn.jsonl"):
            u = board_uris(r["prev_pedalboard_json"]) | board_uris(r["updated_pedalboard_json"])
            rows.append(("multi", sp, r["pair_id"], u))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-share", type=float, default=0.05)
    ap.add_argument("--min-boards", type=int, default=8)
    args = ap.parse_args()
    idx = {u: engine().resolve(u) for u in v5_uris()}
    rows = load_all()
    train_rows = [r for r in rows if r[1] == "train"]
    inst = collections.Counter(u for r in train_rows for u in r[3])
    tot_inst = sum(inst.values())
    occ = collections.Counter(u for r in rows for u in r[3])
    pools = collections.defaultdict(list)
    for u, m in idx.items():
        if inst[u] / tot_inst > args.max_share or occ[u] < args.min_boards:
            continue
        name, g = m["name"], m.get("group")
        if g == "amp_cab_sim":
            if "cab" in name.lower():
                continue
            pools["bass_amp" if name in BASS_AMPS else "guitar_amp"].append(u)
        elif g in QUOTA:
            pools[g].append(u)
    rng = random.Random(args.seed)
    best = None
    for _ in range(args.search):
        held = set()
        for g, q in QUOTA.items():
            if len(pools[g]) < q:
                raise SystemExit(f"pool too small for {g}: {len(pools[g])}")
            held |= set(rng.sample(pools[g], q))
        removed = sum(1 for r in train_rows if r[3] & held)
        if best is None or removed < best[0]:
            best = (removed, held)
    removed, held = best
    assign = {}
    for kind, sp, sid, us in rows:
        assign[sid] = ("zs_" + sp) if (us & held) else sp
    c = collections.Counter((k, assign[s]) for k, _sp, s, _u in rows)
    per_dev = {idx[u]["name"]: sum(1 for r in rows if u in r[3]) for u in held}
    out = {"seed": args.seed, "heldout_uris": sorted(held), "heldout_names": sorted(idx[u]["name"] for u in held),
           "heldout_by_group": {g: sorted(idx[u]["name"] for u in held if (idx[u]["name"] in BASS_AMPS and g == "bass_amp") or
                                       (g == "guitar_amp" and idx[u].get("group") == "amp_cab_sim" and idx[u]["name"] not in BASS_AMPS) or
                                       idx[u].get("group") == g) for g in QUOTA},
           "boards_per_heldout_device": per_dev,
           "train_removed": removed, "train_total": len(train_rows), "train_removed_frac": round(removed / len(train_rows), 4),
           "counts": {f"{k}:{a}": n for (k, a), n in sorted(c.items())}}
    d = OUT / "splits"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / "device_split.json", "w"), ensure_ascii=False, indent=1)
    json.dump(assign, open(d / "sample_assignment.json", "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "heldout_uris"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
