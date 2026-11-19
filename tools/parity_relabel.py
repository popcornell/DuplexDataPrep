"""Compare a `duplexdataprep relabel` shard with the standalone openyap-relabel shard it replaces.

    python tools/parity_relabel.py <old shard dir> <new shard dir> [old dnsmos csv]

Old rows are keyed (conv, spk) with ids <conv>_<spk>_NNNNN; new rows by stream
<conv>-<spk> with ids <conv>-<spk>_NNNNN. Only the conversations present in the
new shard are compared.
"""
import collections
import csv
import json
import sys


def load(path, old):
    rows = {}
    for ln in open(path):
        r = json.loads(ln)
        if old:
            conv, spk, i = r["id"].rsplit("_", 2)
            r["id"] = f"{conv}-{spk}_{i}"
        rows[r["id"]] = r
    return rows


def main():
    old_dir, new_dir = sys.argv[1:3]
    new_seg = load(f"{new_dir}/segments.jsonl", False)
    streams = {k.rsplit("_", 1)[0] for k in new_seg}
    keep = lambda rows: {k: v for k, v in rows.items() if k.rsplit("_", 1)[0] in streams}  # noqa: E731
    old_seg = keep(load(f"{old_dir}/segments.jsonl", True))
    same_b = sum(1 for k, r in new_seg.items() if k in old_seg and
                 (old_seg[k]["start"], old_seg[k]["end"]) == (r["start"], r["end"]))
    same_t = sum(1 for k, r in new_seg.items() if k in old_seg and
                 old_seg[k]["provided_text"].split() == r["provided_text"].split())
    print(f"streams {len(streams)}; segments old {len(old_seg)} new {len(new_seg)}; "
          f"same boundaries {same_b}, same reference text {same_t}")

    def agree(name, key):
        o, n = keep(load(f"{old_dir}/{name}", True)), load(f"{new_dir}/{name}", False)
        common = [k for k in n if k in o]
        same = sum(o[k][key] == n[k][key] for k in common)
        diff = collections.Counter((o[k][key], n[k][key]) for k in common if o[k][key] != n[k][key])
        print(f"{name}: {len(common)} common rows, same {key} {same} ({100 * same / max(len(common), 1):.2f} %)"
              + (f"; differing (old, new): {diff.most_common(5)}" if diff else ""))
        return o, n, common

    agree("filtered.jsonl", "status")
    agree("filtered.jsonl", "text")
    o, n, common = agree("final/segments.jsonl", "final")
    both = [k for k in common if o[k]["words"] and n[k]["words"] and len(o[k]["words"]) == len(n[k]["words"])]
    if both:
        d = sorted(abs(a[0] - b[0]) for k in both for a, b in zip(o[k]["words"], n[k]["words"]))
        print(f"word starts, {len(d)} words in {len(both)} segments with equal word counts: "
              f"median |old - new| {1000 * d[len(d) // 2]:.0f} ms, p95 {1000 * d[95 * len(d) // 100]:.0f} ms, "
              f"max {1000 * d[-1]:.0f} ms")
    if len(sys.argv) > 3:
        old_m = {(r["conv"], r["spk"]): r for r in csv.DictReader(open(sys.argv[3]))}
        for r in csv.DictReader(open(f"{new_dir}/../dnsmos.csv")):
            conv, spk = r["stream"].rsplit("-", 1)
            om = old_m.get((conv, spk), {})
            print(f"dnsmos {r['stream']}: ovr old {om.get('ovr_median')} new {r['ovr_median']}; "
                  f"speech_s old {om.get('speech_s')} new {r['speech_s']}")


if __name__ == "__main__":
    main()
