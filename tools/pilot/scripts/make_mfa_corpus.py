"""Write an MFA corpus from filtered.jsonl: <out>/mfa/corpus/<conv>_<spk>/<id>.wav + .lab.

All non-empty segments are written (trusted and flagged) so the MFA report can compare alignment
quality by filter status. One speaker directory per stream, so MFA adapts per speaker.
Also writes <out>/mfa/oov.txt: words missing from the MFA dictionary (for G2P).
"""
import argparse
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SR, SegmentAudio, read_jsonl, run_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--dict", required=True, help="MFA pronunciation dictionary (word first column)")
    ap.add_argument("--source", choices=["nemotron", "provided"], default="nemotron",
                    help="text for the .lab files: cleaned Nemotron (filtered.jsonl) or the provided labels")
    a = ap.parse_args()
    out = run_dir(a.run)
    rows = [r for r in read_jsonl(os.path.join(out, "filtered.jsonl")) if r["text"].split()]
    suffix = "" if a.source == "nemotron" else "_prov"
    if a.source == "provided":
        from agreement import mfa_norm
        prov = {s["id"]: s.get("provided_text") or "" for s in read_jsonl(os.path.join(out, "segments.jsonl"))}
        for r in rows:
            r["text"] = mfa_norm(prov[r["id"]])
        rows = [r for r in rows if r["text"].split() and "<pii>" not in r["text"]]
    audio = SegmentAudio(a.run)
    corpus = os.path.join(out, "mfa", "corpus" + suffix)
    nemo_corpus = os.path.join(out, "mfa", "corpus")
    vocab = set()
    for r in rows:
        d = os.path.join(corpus, f"{r['conv']}_{r['spk']}")
        os.makedirs(d, exist_ok=True)
        wav = os.path.join(d, r["id"] + ".wav")
        src = os.path.join(nemo_corpus, f"{r['conv']}_{r['spk']}", r["id"] + ".wav")
        if suffix and os.path.exists(src):
            os.link(src, wav)                       # same audio, no extra copy
        else:
            sf.write(wav, audio.get(r), SR, subtype="PCM_16")
        open(os.path.join(d, r["id"] + ".lab"), "w").write(r["text"] + "\n")
        vocab.update(r["text"].split())
    known = {ln.split("\t", 1)[0].split(" ", 1)[0] for ln in open(a.dict, encoding="utf8")}
    oov = sorted(vocab - known)
    open(os.path.join(out, "mfa", f"oov{suffix}.txt"), "w").write("\n".join(oov) + "\n")
    print(f"wrote {len(rows)} segments, vocab {len(vocab)}, OOV {len(oov)}: {oov[:40]}")


if __name__ == "__main__":
    main()
