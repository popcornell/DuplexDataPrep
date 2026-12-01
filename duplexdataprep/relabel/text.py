"""Text normalization for MFA and the style-insensitive comparison used by the filter.

`mfa_norm`  MFA-ready text: written -> spoken form via nemo_text_processing (only
            when digits/symbols occur), lowercase, punctuation stripped
            (apostrophes kept), PII tags -> "<pii>", hyphenated words split
            except filler spellings.
`canon`     comparison only: merges spelling variants of fillers/backchannels.
`loose`     comparison only: also ignores fillers, partial words, repeats and
            informal spellings (gonna/going to ...).
`clean_nemo` Nemotron verbatim -> MFA text: tags removed (<spk:N> flags the
            segment), laughter and trailing-hyphen cut-offs dropped.
"""

from __future__ import annotations

import os
import re

PII_RE = re.compile(r"\[[A-Z_]+_\d+\]")
NEEDS_TN = re.compile(r"[\d$%&@+#/=€£]")
FILLERS = {"um", "uh", "hmm", "mhm", "uh-uh", "ah", "oh", "er"}
CANON = {
    **dict.fromkeys(["umm", "ummm", "uhm", "erm"], "um"),
    **dict.fromkeys(["uhh", "uhhh"], "uh"),
    **dict.fromkeys(["hm", "hmmm", "mm"], "hmm"),
    **dict.fromkeys(["mhmm", "mm-hmm", "mm-hm", "mmhmm", "mmhm", "uh-huh", "uhhuh", "mhm"], "mhm"),
    **dict.fromkeys(["mm-mm", "uh-uh", "nuh-uh"], "uh-uh"),
    "ok": "okay", "yea": "yeah",
}
SPK_RE = re.compile(r"<spk[: ]\d+>")
TAG_RE = re.compile(r"<[a-z]+:[^>]*>")  # Nemotron tags: <spk:N>, <sty:stt:...>, <ev:laughter>
LAUGH = {"laughs", "laughter", "laugh", "laughing", "chuckles", "giggles"}
LAUGH_SYL = {"ha", "he", "haha", "hahaha", "hehe", "heh", "hah"}
CUTOFF_RE = re.compile(r"(?<!\S)[A-Za-z']+-(?=\s|$)")
LOOSE_MAP = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "cause": "because",
             "kinda": "kind of", "sorta": "sort of", "ya": "you", "yep": "yeah", "yup": "yeah",
             "nope": "no", "alright": "all right", "outta": "out of", "lotta": "lot of"}

_tn = None


def tn(text: str) -> str:
    global _tn
    if _tn is None:
        from nemo_text_processing.text_normalization.normalize import Normalizer
        cache = os.environ.get("NEMO_TN_CACHE", os.path.expanduser("~/.cache/nemo_text_processing"))
        os.makedirs(cache, exist_ok=True)
        _tn = Normalizer(input_case="cased", lang="en", cache_dir=cache)
    return _tn.normalize(text, punct_post_process=True)


def mfa_norm(text):
    if text is None:
        return None
    t = PII_RE.sub(" PIITAG ", text).replace("’", "'").replace("‘", "'")
    if NEEDS_TN.search(t):
        try:
            t = tn(t)
        except Exception:  # noqa: BLE001 - keep the written form rather than drop the segment
            pass
    t = t.lower().replace("piitag", "<pii>").replace("all right", "alright")
    t = re.sub(r"[^\w'<>\- ]+", " ", t)
    toks = []
    for w in t.split():
        w = w.strip("'-")
        if not w:
            continue
        if "-" in w and w not in CANON:
            toks.extend(p for p in w.split("-") if p)
        else:
            toks.append(w)
    return " ".join(toks)


def canon(text):
    return None if text is None else " ".join(CANON.get(w, w) for w in text.split())


def edits(ref: str, hyp: str):
    import jiwer
    r, h = ref.split(), hyp.split()
    if not r and not h:
        return 0, 0, 0, 0
    if not r:
        return 0, 0, len(h), 0
    if not h:
        return 0, len(r), 0, len(r)
    o = jiwer.process_words(ref, hyp)
    return o.substitutions, o.deletions, o.insertions, len(r)


def wer(e):
    s, d, i, n = e
    return (s + d + i) / n if n else (0.0 if i == 0 else float("inf"))


def drop_laughs(words):
    out, i = [], 0
    while i < len(words):
        if words[i] in LAUGH:
            i += 1
            continue
        j = i
        while j < len(words) and words[j] in LAUGH_SYL:
            j += 1
        if j - i >= 2:          # "ha ha", "he he he ..." = laughter
            i = j
            continue
        out.append(words[i])
        i += 1
    return out


def clean_nemo(text):
    """-> (MFA text, heard-several-speakers flag)."""
    text = text or ""
    multi = bool(SPK_RE.search(text))
    text = TAG_RE.sub(" ", text)
    text = re.sub(r"[\[(](laugh\w*|chuckles?)[\])]", " ", text, flags=re.I)
    text = CUTOFF_RE.sub(" ", text)
    return " ".join(drop_laughs(mfa_norm(text).split())), multi


def loose(text):
    ws = canon(mfa_norm(TAG_RE.sub(" ", text or ""))).split()
    ws = " ".join(LOOSE_MAP.get(w, w) for w in drop_laughs(ws)).split()
    ws = [w for w in ws if w not in FILLERS | {"mhm", "hmm", "uh-uh"} and not (len(w) == 1 and w not in "ai")]
    out = []
    for w in ws:
        if out and out[-1] == w:
            continue
        out.append(w)
        if len(out) >= 4 and out[-2:] == out[-4:-2]:
            del out[-2:]
    return " ".join(out)


def lwer(ref, hyp):
    """Loose WER of hyp against ref; None if both are (nearly) empty."""
    r, h = loose(ref), loose(hyp)
    if not r.split() and not h.split():
        return None
    if not r.split():
        return 1.0
    return wer(edits(r, h))
