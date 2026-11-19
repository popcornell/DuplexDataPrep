"""Dictionary building around `mfa g2p` (the job script runs MFA itself).

mfa-prep: OOV words of the split corpus -> G2P input. Only plain [a-z'-]
          spellings go to G2P: accented words are folded to ASCII and renamed
          back afterwards; anything else (CJK, words over 30 letters such as a
          2,044-letter 'hehe...') is left out and aligned as unknown --
          non-English letters hung MFA's G2P workers, long runs stalled it.
mfa-dict: pretrained dictionary + G2P pronunciations (renamed back) -> custom dictionary.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata


def prep_oov(run, base_dict, log=print) -> dict:
    m = run / "mfa"
    known = {ln.split("\t", 1)[0] for ln in open(base_dict, encoding="utf8")}
    vocab = {w for ln in open(m / "split_map_stream.jsonl") for w in json.loads(ln)["text"].split()}
    oov = sorted(vocab - known)
    (m / "oov_stream.txt").write_text("\n".join(oov) + "\n", encoding="utf8")
    keep, back = set(), {}
    for w in oov:
        f = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode()
        if re.fullmatch(r"[a-z'-]+", f) and re.search("[a-z]", f) and len(f) <= 30:
            keep.add(f)
            back.setdefault(f, []).append(w)
    (m / "oov_g2p.txt").write_text("\n".join(sorted(keep)) + ("\n" if keep else ""), encoding="utf8")
    with open(m / "oov_fold.json", "w") as fh:
        json.dump(back, fh)
    for stale in ("oov_g2p.dict", "oov_stream.dict"):
        (m / stale).unlink(missing_ok=True)
    stats = {"run": str(run), "vocab": len(vocab), "oov": len(oov), "to_g2p": len(keep)}
    log(json.dumps(stats), flush=True)
    return stats


def build_dict(run, base_dict, log=print) -> dict:
    m = run / "mfa"
    g2p, fold = m / "oov_g2p.dict", m / "oov_fold.json"
    n_g2p = 0
    oov_dict = m / "oov_stream.dict"
    if g2p.exists() and g2p.stat().st_size:
        back = json.load(open(fold))
        with open(oov_dict, "w", encoding="utf8") as f:
            for ln in open(g2p, encoding="utf8"):
                c = ln.rstrip("\n").split("\t")
                for w in back.get(c[0], []):
                    f.write(w + "\t" + c[-1] + "\n")
                    n_g2p += 1
    out = m / "custom_stream.dict"
    n = 0
    with open(out, "w", encoding="utf8") as f:
        for path in [base_dict] + ([oov_dict] if os.path.exists(oov_dict) else []):
            for ln in open(path, encoding="utf8"):
                c = ln.rstrip("\n").split("\t")
                if len(c) >= 2 and c[-1].strip():
                    f.write(c[0] + "\t" + c[-1] + "\n")
                    n += 1
    stats = {"run": str(run), "dictionary": str(out), "entries": n, "g2p_entries": n_g2p}
    log(json.dumps(stats), flush=True)
    return stats
