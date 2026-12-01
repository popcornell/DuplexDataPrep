"""Command line: `python -m duplexdataprep <stage> <corpus> ...`.

Every stage takes a corpus name; paths and defaults come from that corpus's
YAML config, which `--config` can point elsewhere.
"""

from __future__ import annotations

import argparse
import json
import sys

from .core.collect import collect
from .core.prep import build_corpus
from .corpora import available, get_source


RELABEL_STEPS = ["streams", "segment", "nemotron", "granite", "filter", "split", "mfa-prep",
                 "mfa-dict", "finalize", "summary", "dnsmos-filter", "export", "omniio", "paths", "plan"]


def run_relabel(source, a):
    """One relabel step; per-shard steps loop over `--shards`."""
    from .relabel.config import relabel_config, shard_dirs
    cfg = relabel_config(source)
    if a.step == "plan":        # what the jobs read: audio per stage, enabled stages
        from .relabel.config import copy_variants
        return {"audio": cfg["audio"], "stages": cfg["stages"], "copies_16k": copy_variants(cfg),
                "out": str(cfg["out"]), "dnsmos_csv": str(cfg["dnsmos_csv"])}
    if a.step == "streams":
        from .relabel.streams import write_streams
        return write_streams(source, cfg, limit=a.limit, overwrite=a.overwrite)
    if a.step == "summary":
        from .relabel.report import summary
        return summary(source, cfg, final_dir=a.final_dir)
    if a.step == "dnsmos-filter":
        if not cfg["stages"]["dnsmos"]:
            raise SystemExit("relabel dnsmos-filter: relabel.stages.dnsmos is false")
        from .relabel.report import dnsmos_filter
        return dnsmos_filter(source, cfg, final_dir=a.final_dir)
    if a.step == "export":
        from .relabel.export import export
        return export(source, cfg, statuses=tuple(a.statuses.split(",")),
                      use_dnsmos=not a.no_dnsmos, final_dir=a.final_dir)

    if a.step == "omniio":
        from .relabel.omniio import write_omniio
        return write_omniio(source, cfg, clips=a.clips, workers=a.workers, final_dir=a.final_dir)

    shards = None if a.shards == "all" else [int(x) for x in a.shards.split(",")]
    runs = shard_dirs(cfg, shards)
    if a.step == "paths":
        return [str(r) for r in runs]
    if a.step in ("mfa-prep", "mfa-dict") and not a.base_dict:
        raise SystemExit(f"relabel {a.step} needs --base-dict")
    if a.step in ("segment", "nemotron", "granite", "split", "finalize"):
        from .relabel.common import check_variants
        for run in runs:
            check_variants(run, cfg)
    if a.step in ("split", "mfa-prep", "mfa-dict") and not cfg["stages"]["mfa"]:
        raise SystemExit(f"relabel {a.step}: relabel.stages.mfa is false")
    aud, stages = cfg["audio"], cfg["stages"]
    out = []
    for run in runs:
        if a.step == "segment":
            from .relabel.segment import segment_shard
            if (run / "segments.jsonl").exists() and not a.overwrite:
                out.append({"run": str(run), "skipped": "segments.jsonl exists"})
                continue
            from .relabel.config import copy_variants
            out.append(segment_shard(run, cfg["segment"], variants=copy_variants(cfg),
                                     vad_variant=aud["segment"], workers=a.workers))
        elif a.step == "nemotron":
            from .relabel.asr import run_nemotron
            out.append(run_nemotron(run, cfg["nemotron"], variant=aud["asr"]))
        elif a.step == "granite":
            from .relabel.asr import run_granite
            out.append(run_granite(run, cfg["granite"], variant=aud["asr"]))
        elif a.step == "filter":
            from .relabel.filter import filter_shard
            out.append(filter_shard(run, cfg["filter"], cfg["nemotron"].get("prompt", "verbatim"),
                                    use_granite=stages["granite"]))
        elif a.step == "split":
            from .relabel.split import split_shard
            out.append(split_shard(run, cfg["split"], variant=aud["mfa"]))
        elif a.step == "mfa-prep":
            from .relabel.mfa import prep_oov
            out.append(prep_oov(run, a.base_dict))
        elif a.step == "mfa-dict":
            from .relabel.mfa import build_dict
            out.append(build_dict(run, a.base_dict))
        elif a.step == "finalize":
            from .relabel.finalize import finalize_shard
            out.append(finalize_shard(run, cfg["finalize"], final_dir=a.final_dir,
                                      variant=aud["segment"], use_mfa=stages["mfa"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="duplexdataprep")
    sub = ap.add_subparsers(dest="stage", required=True)

    def corpus_args(p):
        p.add_argument("corpus", choices=available())
        p.add_argument("--config", default=None,
                       help="YAML config for this corpus (default: packaged)")

    p = sub.add_parser("prep", help="build a sharded MFA corpus")
    corpus_args(p)
    p.add_argument("--corpus-dir", required=True)
    p.add_argument("--n-shards", type=int, default=None,
                   help="default: prep.n_shards from the config")
    p.add_argument("--limit", type=int, default=0,
                   help="only the first N recordings (pilot)")
    p.add_argument("--report", default=None, help="write a JSON summary here")

    c = sub.add_parser("collect", help="fold aligned TextGrids back into supervisions")
    corpus_args(c)
    c.add_argument("--aligned-dir", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--phones", action="store_true", help="also emit phone alignments")
    c.add_argument("--report", default=None)

    e = sub.add_parser("extract", help="materialise per-speaker audio (candor, sssd)")
    corpus_args(e)
    e.add_argument("--shard", type=int, default=0)
    e.add_argument("--n-shards", type=int, default=1)
    e.add_argument("--jobs", type=int, default=8)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--overwrite", action="store_true")
    e.add_argument("--from-tar", action="store_true",
                   help="candor: read Candor.tar (`tar:`) into the duplex layout (`layout_root:`)")
    e.add_argument("--report", default=None)

    m = sub.add_parser("manifest",
                       help="build Lhotse-style manifests from a raw release "
                            "(only for corpora that ship none)")
    corpus_args(m)
    m.add_argument("--split", default=None,
                   help="default: split from the config; `all` where a corpus "
                        "builds every split at once")
    m.add_argument("--out-dir", default=None)
    m.add_argument("--limit", type=int, default=0, help="only the first N sessions")
    m.add_argument("--report", default=None)

    r = sub.add_parser("restore", help="Sidon speech restoration (GPU)")
    corpus_args(r)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n-shards", type=int, default=1)
    r.add_argument("--limit", type=int, default=0, help="only the first N recordings")
    r.add_argument("--device", default="cuda")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--report", default=None)

    d = sub.add_parser("dnsmos", help="DNSMOS P.835 per speaker channel, speech only (CPU)")
    corpus_args(d)
    d.add_argument("--out", default=None,
                   help="CSV (+ .details.jsonl.gz); resumable. Default: relabel.dnsmos_csv")
    d.add_argument("--shard", type=int, default=0)
    d.add_argument("--n-shards", type=int, default=1)
    d.add_argument("--limit", type=int, default=0, help="only the first N recordings")
    d.add_argument("--audio", default=None, choices=["raw", "restored"],
                   help="default: relabel.audio.dnsmos, else audio.use")
    d.add_argument("--workers", type=int, default=32)
    d.add_argument("--no-resume", action="store_true")

    k = sub.add_parser("cuts", help="MFA supervisions -> FastMSS-ready CutSets (lhotse)")
    corpus_args(k)
    k.add_argument("--supervisions", nargs="+", required=True,
                   help="collected MFA supervision manifest(s), e.g. one per shard")
    k.add_argument("--recordings", required=True)
    k.add_argument("--out-dir", required=True)
    k.add_argument("--prefix", default=None, help="default: the corpus name")
    k.add_argument("--resample", type=int, default=None,
                   help="lazily resample recordings to this rate (e.g. 16000)")
    k.add_argument("--blocklist", default=None,
                   help="JSON list of channel file_ids to drop from the utterance cuts")
    k.add_argument("--report", default=None)

    s = sub.add_parser("config", help="print the resolved config for a corpus")
    corpus_args(s)

    rl = sub.add_parser("relabel", help="pseudo-labels: re-transcribe, filter, align (see README)")
    rl.add_argument("step", choices=RELABEL_STEPS)
    corpus_args(rl)
    rl.add_argument("--shards", default="all", help="`all` or a comma list, e.g. 0,3")
    rl.add_argument("--workers", type=int, default=32, help="segment: CPU worker processes")
    rl.add_argument("--limit", type=int, default=0, help="streams: only the first N recordings")
    rl.add_argument("--overwrite", action="store_true", help="streams/segment: rebuild existing")
    rl.add_argument("--base-dict", default=None, help="mfa-prep/mfa-dict: pretrained MFA dictionary")
    rl.add_argument("--final-dir", default="final")
    rl.add_argument("--statuses", default="ok", help="export: comma list of final statuses to keep")
    rl.add_argument("--no-dnsmos", action="store_true", help="export: ignore the DNSMOS stream filter")
    rl.add_argument("--clips", action="store_true",
                    help="omniio: also archive the ok segments of kept streams as clips")

    a = ap.parse_args(argv)
    source = get_source(a.corpus, config=a.config)

    if a.stage == "relabel":
        stats = run_relabel(source, a)
        print(json.dumps(stats, indent=2, default=str), flush=True)
        return 0

    if a.stage == "prep":
        n_shards = a.n_shards or source.config.get("prep", {}).get("n_shards", 60)
        stats = build_corpus(source, a.corpus_dir, n_shards=n_shards,
                             limit=a.limit, report=a.report)
    elif a.stage == "collect":
        stats = collect(source, a.aligned_dir, a.output,
                        phones=a.phones, report=a.report)
    elif a.stage == "manifest":
        try:
            stats = source.build_manifests(split=a.split, out_dir=a.out_dir,
                                           limit=a.limit, report=a.report)
        except NotImplementedError as exc:
            print(f"[duplexdataprep] {exc}", file=sys.stderr)
            return 2
    elif a.stage == "extract":
        if a.corpus == "candor" and a.from_tar:
            from .corpora.candor.from_tar import extract_from_tar as extract
        elif a.corpus == "candor":
            from .corpora.candor.extract import extract
        elif a.corpus == "sssd":
            from .corpora.sssd.extract import extract
        else:
            print(f"[duplexdataprep] {a.corpus} audio needs no extraction step",
                  file=sys.stderr)
            return 2
        stats = extract(source, shard=a.shard, n_shards=a.n_shards, jobs=a.jobs,
                        limit=a.limit, overwrite=a.overwrite, report=a.report)
    elif a.stage == "restore":
        from .core.restore import restore
        try:
            stats = restore(source, shard=a.shard, n_shards=a.n_shards, limit=a.limit,
                            overwrite=a.overwrite, device=a.device, report=a.report)
        except NotImplementedError as exc:
            print(f"[duplexdataprep] {exc}", file=sys.stderr)
            return 2
        if stats["failures"]:
            print(json.dumps(stats, indent=2), flush=True)
            return 1
    elif a.stage == "dnsmos":
        from .core.dnsmos import score
        from .relabel.config import relabel_config
        rcfg = None
        if a.out is None or a.audio is None:
            try:
                rcfg = relabel_config(source)
            except ValueError:          # no relabel.out: only fatal without --out
                if a.out is None:
                    raise
        out = a.out or rcfg["dnsmos_csv"]
        audio = a.audio or (rcfg["audio"]["dnsmos"] if rcfg else None)
        stats = score(source, out, shard=a.shard, n_shards=a.n_shards, limit=a.limit,
                      audio=audio, workers=a.workers, resume=not a.no_resume)
    elif a.stage == "cuts":
        from .core.cuts import build_cuts
        blocked = set()
        if a.blocklist:
            with open(a.blocklist) as fh:
                blocked = {source.stem_key(f) for f in json.load(fh)}
        stats = build_cuts(a.recordings, a.supervisions, a.out_dir,
                           a.prefix or a.corpus, resample=a.resample,
                           blocked=blocked, report=a.report)
    else:
        stats = source.config

    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
