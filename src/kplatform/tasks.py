"""Task handlers run by workers. Each one does a bounded piece of work and may fan out more jobs.

ingest_source --+-- ingest_parquet x files | ingest_segment x segments     (per segment, parallel)
                +-- calibrate (after all ingests): event thresholds, optical-flow calibration
                      +-- score_segments x chunks: flags, fault bench, Kuration ego-motion -> windows
                      +-- health (after all scores): thresholds, verdict + likely cause per segment
build_dataset    recipe -> Kuration pipeline -> manifest + shards + datasheet
export_bundle    dataset -> self-contained training run dir (tar) for the GPU host
publish_model    uploaded model -> Hugging Face Hub
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

import kdrive
from kdrive import causes, comma, events, faults, recipes
from kdrive import verdicts as vd

from . import queue, storage
from .db import Calibration, Dataset, Model, Segment, Source, User, Window, session

DEMO_URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/data/"
SCORE_CHUNK = 4          # segments per score job (container start-up vs parallelism)
WINDOW_COLS = ("ego_corr", "ego_peak_corr", "ego_lag_s", "ego_gain", "ego_state_std",
               "ego_action_std", "ego_measured", "curve_rate", "lane_rate", "brake_rate",
               "yaw_abs_mean")


class Ctx:
    def __init__(self, job):
        self.job = job
        self.p = job.params

    def progress(self, frac: float, message: str = "") -> None:
        queue.set_state(self.job.id, progress=float(min(max(frac, 0.0), 1.0)),
                        message=message)

    def spawn(self, specs: list[tuple], deps_last: bool = True) -> list:
        """Create child jobs [(type, params, kwargs)], the last one depending on all others."""
        with session() as s:
            made = []
            for i, (type_, params, kw) in enumerate(specs):
                if deps_last and i == len(specs) - 1 and len(specs) > 1:
                    kw = {**kw, "deps": [j.id for j in made]}
                made.append(queue.create(s, self.job.owner_id, type_, params,
                                         parent_id=self.job.id, **kw))
        queue.dispatch(made)
        return made


def _source(sid: int) -> Source:
    with session() as s:
        return s.get(Source, sid)


def _set_source(sid: int, **values) -> None:
    with session() as s:
        src = s.get(Source, sid)
        for k, v in values.items():
            setattr(src, k, v)
        owner = src.owner_id
        payload = src.to_dict()
    queue.publish(owner, "source", {"source": payload})


def _calibration(sid: int, kind: str) -> dict | None:
    with session() as s:
        c = s.scalars(select(Calibration).where(Calibration.source_id == sid,
                                                Calibration.kind == kind)
                      .order_by(Calibration.id.desc())).first()
        return c.params if c else None


def _recorded_at(route: str) -> str | None:
    try:
        stamp = route.split("|", 1)[1] if "|" in route else route.split("__", 1)[1]
        return dt.datetime.strptime(stamp, "%Y-%m-%d--%H-%M-%S").isoformat()
    except (IndexError, ValueError):
        return None


# ----------------------------------------------------------------------------- ingest

def _ensure_demo(pattern: str) -> list[str]:
    import urllib.request
    files = sorted(glob.glob(pattern))
    if files:
        return files
    d = Path("data/comma2k19/data")
    d.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        name = f"demo-0000{i}-of-00003.parquet"
        if not (d / name).exists():
            urllib.request.urlretrieve(DEMO_URL + name, d / f"{name}.part")
            (d / f"{name}.part").rename(d / name)
    return sorted(glob.glob(str(d / "demo-*.parquet")))


def ingest_source(ctx: Ctx) -> None:
    from kdrive.ingest import select_prefixes, split_routes

    sid = ctx.p["source_id"]
    src = _source(sid)
    _set_source(sid, status="ingesting")
    opts = src.options or {}
    listing: list[tuple[str, str]] = []          # (external segment id, locator)
    if src.kind == "comma2k19-parquet":
        import pyarrow.parquet as pq
        files = _ensure_demo(src.uri)
        for f in files:
            for seg_id in pq.read_table(f, columns=["segment_id"])["segment_id"].to_pylist():
                listing.append((seg_id, f))
        listing = listing[:opts.get("limit") or None]
    elif src.kind == "comma2k19-zip":
        from kdrive.remote_zip import open_zip
        prefixes = select_prefixes(comma.zip_segments(open_zip(src.uri)),
                                   routes=opts.get("routes"), per_route=opts.get("per_route"),
                                   limit=opts.get("limit"))
        listing = [("/".join(p.rstrip("/").split("/")[-2:]), p) for p in prefixes]
    else:
        raise ValueError(f"unknown source kind {src.kind!r}")
    if not listing:
        raise ValueError("source contains no segments")

    splits = split_routes([comma.route_of(e) for e, _ in listing], opts.get("test_frac", 0.2),
                          opts.get("seed", 7))
    with session() as s:
        s.execute(delete(Segment).where(Segment.source_id == sid))
        for ext, loc in listing:
            route = comma.route_of(ext)
            s.add(Segment(owner_id=src.owner_id, source_id=sid, external_id=ext,
                          safe_id=comma.safe_id(ext), vehicle=ext.split("|", 1)[0],
                          route=route, recorded_at=_recorded_at(ext.rsplit("/", 1)[0]),
                          locator=loc, split="test" if route in splits["test_routes"] else "pool"))
    if src.kind == "comma2k19-parquet":
        files = sorted({loc for _, loc in listing})
        children = [("ingest_parquet", {"source_id": sid, "file": f}, {"cpus": 1, "mem_gb": 2})
                    for f in files]
    else:
        children = [("ingest_segment", {"source_id": sid, "locator": loc},
                     {"cpus": 1, "mem_gb": 1.5}) for _, loc in listing]
    children.append(("calibrate", {"source_id": sid}, {"cpus": 2, "mem_gb": 2}))
    ctx.spawn(children)
    _set_source(sid, stats={"started": (src.stats or {}).get("started") or
                            ctx.job.created_at.isoformat(),
                            "segments": len(listing), "routes": len(set(
        comma.route_of(e) for e, _ in listing)), "splits": splits})
    ctx.progress(1.0, f"{len(listing)} segments, {len(children) - 1} ingest jobs")


def _mark_ingested(sid: int, seg: comma.Segment, has_video: bool) -> None:
    with session() as s:
        row = s.scalars(select(Segment).where(Segment.source_id == sid,
                                              Segment.external_id == seg.segment_id)).first()
        if row is None:
            return
        row.n_frames, row.has_video, row.status = len(seg), has_video, "ingested"
        owner, payload = row.owner_id, row.to_dict()
    queue.publish(owner, "segment", {"segment": payload})


def ingest_parquet(ctx: Ctx) -> None:
    sid = ctx.p["source_id"]
    src = _source(sid)
    run = storage.source_dir(src.owner_id, sid)
    with session() as s:
        wanted = set(s.scalars(select(Segment.external_id).where(Segment.source_id == sid,
                                                                 Segment.locator == ctx.p["file"])))
    done = 0
    for seg in comma.iter_parquet(ctx.p["file"]):
        if seg.segment_id not in wanted:
            continue
        comma.save_npz(seg, run / "segments" / f"{seg.safe_id}.npz")
        if seg.preview_png:
            (run / "previews" / f"{seg.safe_id}.png").write_bytes(seg.preview_png)
        _mark_ingested(sid, seg, False)
        done += 1
        ctx.progress(done / len(wanted), f"{done}/{len(wanted)} segments")


def ingest_segment(ctx: Ctx) -> None:
    from kdrive.ingest import decode_hevc
    from kdrive.remote_zip import open_zip

    sid = ctx.p["source_id"]
    src = _source(sid)
    run = storage.source_dir(src.owner_id, sid)
    zf = open_zip(src.uri)
    seg = comma.read_zip_member(zf, ctx.p["locator"])
    has_video = bool((src.options or {}).get("video"))
    if has_video:
        ctx.progress(0.3, "decoding video")
        frames = decode_hevc(zf.read(f"{ctx.p['locator']}/video.hevc"))
        n = min(len(frames), len(seg))
        seg = seg.trimmed(n)
        np.save(run / "frames" / f"{seg.safe_id}.npy", frames[:n])
    comma.save_npz(seg, run / "segments" / f"{seg.safe_id}.npz")
    if seg.preview_png:
        (run / "previews" / f"{seg.safe_id}.png").write_bytes(seg.preview_png)
    _mark_ingested(sid, seg, has_video)


def calibrate(ctx: Ctx) -> None:
    sid = ctx.p["source_id"]
    src = _source(sid)
    run = storage.source_dir(src.owner_id, sid)
    with session() as s:
        rows = s.scalars(select(Segment).where(Segment.source_id == sid,
                                               Segment.status == "ingested")).all()
    if not rows:
        raise ValueError("no segment ingested successfully")
    pool = [comma.load_npz(run / "segments" / f"{r.safe_id}.npz")[0]
            for r in rows if r.split == "pool"]
    th = events.fit_thresholds(pool or [comma.load_npz(run / "segments" /
                                                       f"{rows[0].safe_id}.npz")[0]])
    video = any(r.has_video for r in rows)
    # meta.json keeps the source dir usable by the kdrive CLI tools (flowcheck, explorer)
    (run / "meta.json").write_text(json.dumps({"run": f"source-{sid}", "video": video,
        "event_thresholds": th, "fault_types": list(faults.FAULT_TYPES),
        "segments": [{"id": r.safe_id, "segment_id": r.external_id, "route": r.route,
                      "split": r.split, "n_frames": r.n_frames, "has_video": r.has_video}
                     for r in rows]}, indent=1))
    with session() as s:
        s.add(Calibration(source_id=sid, kind="events", params=th))
    if video:
        ctx.progress(0.3, "calibrating optical flow against the IMU")
        from kdrive import flowcheck
        calib = flowcheck.run(run, limit=20, jobs=2, results_root=str(run / "results"))
        with session() as s:
            s.add(Calibration(source_id=sid, kind="flow", params=calib))
    _set_source(sid, status="scoring", video=video)
    ids = [r.id for r in rows]
    chunks = [ids[i:i + SCORE_CHUNK] for i in range(0, len(ids), SCORE_CHUNK)]
    cpus = 2 if video else 1
    specs = [("score_segments", {"source_id": sid, "segment_ids": c}, {"cpus": cpus, "mem_gb": 2})
             for c in chunks]
    specs.append(("health", {"source_id": sid}, {"cpus": 1, "mem_gb": 2}))
    ctx.spawn(specs)


def score_segments(ctx: Ctx) -> None:
    from kdrive.pipelines import base_pipeline, clean_id

    sid = ctx.p["source_id"]
    src = _source(sid)
    run = storage.source_dir(src.owner_id, sid)
    th = _calibration(sid, "events")
    bench = bool((src.options or {}).get("bench", True))
    with session() as s:
        rows = s.scalars(select(Segment).where(Segment.id.in_(ctx.p["segment_ids"]))).all()
    sources: dict[str, tuple[int, str]] = {}
    for r in rows:
        seg, _ = comma.load_npz(run / "segments" / f"{r.safe_id}.npz")
        fl = events.flags(seg, th)
        clean = run / "segments" / f"{r.safe_id}.npz"
        comma.save_npz(seg, clean, **fl)
        sources[str(clean)] = (r.id, "clean")
        if bench and r.split == "pool":
            for f in faults.FAULT_TYPES:
                path = run / "faulty" / f"{r.safe_id}__{f}.npz"
                comma.save_npz(faults.inject(seg, f), path, **fl)
                sources[str(path)] = (r.id, f)
    ctx.progress(0.2, f"scoring {len(sources)} sources")
    state = "video" if src.video and all(r.has_video for r in rows) else "imu"
    frames = {p: str(run / "frames" / f"{clean_id(p)}.npy") for p in sources}
    kdrive.register()
    res = (base_pipeline(run, sorted(sources), state, frames)
           .sample("drive/uniform", n=1).options(seed=7).collect())
    with session() as s:
        s.execute(delete(Window).where(Window.segment_id.in_([r.id for r in rows])))
        for w in res.all_segments:
            seg_id, variant = sources[w.source_id]
            s.add(Window(owner_id=src.owner_id, source_id=sid, segment_id=seg_id,
                         variant=variant, start=int(w.start_idx), end=int(w.end_idx),
                         **{k: float(w.features.get(k, np.nan)) for k in WINDOW_COLS}))
        for r in s.scalars(select(Segment).where(Segment.id.in_(ctx.p["segment_ids"]))):
            r.status = "scored"
    queue.publish(src.owner_id, "segments_scored", {"source_id": sid,
                                                    "segment_ids": ctx.p["segment_ids"]})


def _window_rows(sid: int, variants: list[str] | None = None) -> list[dict]:
    with session() as s:
        q = select(Window, Segment.external_id, Segment.split).join(
            Segment, Segment.id == Window.segment_id).where(Window.source_id == sid)
        if variants:
            q = q.where(Window.variant.in_(variants))
        out = []
        for w, ext, split in s.execute(q):
            d = {k: getattr(w, k) for k in ("start", "end", "variant", "segment_id", *WINDOW_COLS)}
            d.update(segment=ext, split=split, source=f"{ext}|{w.variant}")
            out.append(d)
        return out


def health(ctx: Ctx) -> None:
    from kdrive.pipelines import detection_table

    sid = ctx.p["source_id"]
    rows = _window_rows(sid)
    by_seg = defaultdict(list)
    for r in rows:
        by_seg[(r["segment"], r["variant"])].append(r)
    clean_pool = {k[0]: v for k, v in by_seg.items() if k[1] == "clean" and v[0]["split"] == "pool"}
    th = vd.tune(clean_pool or {k[0]: v for k, v in by_seg.items() if k[1] == "clean"})
    with session() as s:
        s.add(Calibration(source_id=sid, kind="thresholds", params=th))
    p = {k: th[k] for k in ("tau_corr", "tau_lag", "min_measured", "lag_center")}

    verdict_counts, cause_counts = defaultdict(int), defaultdict(int)
    confusion: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    with session() as s:
        segs = {r.external_id: r for r in s.scalars(select(Segment).where(Segment.source_id == sid))}
        for (ext, variant), ws in by_seg.items():
            v = vd.verdict_for(ws, **p)
            cause, detail = causes.classify(ws, v, th)
            confusion[variant][cause] += 1
            if variant != "clean":
                continue
            row = segs[ext]
            row.verdict, row.cause, row.cause_detail = v["verdict"], cause, detail
            row.median_corr = None if np.isnan(v["median_corr"]) else v["median_corr"]
            row.median_lag_s = None if np.isnan(v["median_lag_s"]) else v["median_lag_s"]
            row.n_measured, row.n_windows = v["n_measured"], v["n_windows"]
            verdict_counts[v["verdict"]] += 1
            cause_counts[cause] += 1
    det_rows = [{**r, "kind": "clean" if r["variant"] == "clean" else "bench",
                 "fault": "none" if r["variant"] == "clean" else r["variant"]} for r in rows]
    detection = detection_table(det_rows, th) if any(r["kind"] == "bench" for r in det_rows) else []
    src = _source(sid)
    _set_source(sid, status="ready", stats={**(src.stats or {}), "thresholds": th,
                                            "verdicts": dict(verdict_counts),
                                            "causes": dict(cause_counts), "detection": detection,
                                            "cause_confusion": {k: dict(v)
                                                                for k, v in confusion.items()}})
    ctx.progress(1.0, " · ".join(f"{verdict_counts.get(k, 0)} {k.lower()}" for k in (
        vd.CONSISTENT, vd.INCONSISTENT, vd.INCONCLUSIVE)))


# ----------------------------------------------------------------------------- datasets

def build_dataset(ctx: Ctx) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from kdrive.pipelines import base_pipeline

    did = ctx.p["dataset_id"]
    with session() as s:
        ds = s.get(Dataset, did)
        ds.status = "building"
        src = s.get(Source, ds.source_id)
    spec = recipes.normalize(ds.recipe_snapshot)
    th = _calibration(src.id, "thresholds")
    run = storage.source_dir(src.owner_id, src.id)
    with session() as s:
        segs = s.scalars(select(Segment).where(Segment.source_id == src.id,
                                               Segment.status == "scored")).all()
    eligible = [r for r in segs if spec["split"] == "all" or r.split == "pool"]
    verdict_of = {r.external_id: r.verdict for r in segs}
    clean_rows = [w for w in _window_rows(src.id, ["clean"])
                  if any(w["segment"] == r.external_id for r in eligible)]
    n = recipes.target_size(spec, len(clean_rows))
    state = "video" if src.video and all(r.has_video for r in eligible) else "imu"
    sources = [str(run / "segments" / f"{r.safe_id}.npz") for r in eligible]
    frames = {p: str(run / "frames" / f"{Path(p).stem}.npy") for p in sources}
    by_path = {str(run / "segments" / f"{r.safe_id}.npz"): r for r in eligible}
    kdrive.register()
    base = base_pipeline(run, sources, state, frames)
    ctx.progress(0.1, f"selecting {n} windows from {len(clean_rows)}")
    res = recipes.compile_pipeline(spec, base, th, n).options(
        seed=spec["output"]["seed"]).collect()
    out = storage.dataset_dir(src.owner_id, did)
    manifest = [{"segment": by_path[w.source_id].external_id, "source": Path(w.source_id).name,
                 "start": int(w.start_idx), "end": int(w.end_idx),
                 **{k: float(w.features.get(k, np.nan)) for k in WINDOW_COLS}}
                for w in res.selected]
    pq.write_table(pa.Table.from_pylist(manifest), out / "manifest.parquet")
    shards = None
    if spec["output"]["shards"]:
        ctx.progress(0.6, "writing Kuration shards")
        wr = (recipes.compile_pipeline(spec, base, th, n).options(seed=spec["output"]["seed"])
              .output(str(out / "shards"), spec=recipes.output_spec(state == "video")))
        shards = {"path": str(out / "shards"), "selected": wr.selected, "shards": len(wr.shards)}
    comp = {"pool": recipes.composition(clean_rows, verdict_of),
            "dataset": recipes.composition(manifest, verdict_of)}
    sheet = {
        "dataset_id": did, "name": ds.name, "created": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {"id": src.id, "name": src.name, "kind": src.kind, "uri": src.uri},
        "recipe": spec, "state_signal": "optical flow" if state == "video" else "IMU gyro",
        "thresholds": th, "target_windows": n, "selected_windows": len(manifest),
        "segments_used": len({m["segment"] for m in manifest}),
        "verdicts_in_pool": {v: sum(1 for r in eligible if r.verdict == v)
                             for v in (vd.CONSISTENT, vd.INCONSISTENT, vd.INCONCLUSIVE)},
        "composition": comp, "shards": shards,
        "kuration_pipeline": res.strategy if isinstance(res.strategy, (dict, list, str)) else
        str(res.strategy),
    }
    (out / "datasheet.json").write_text(json.dumps(sheet, indent=1, default=str))
    with session() as s:
        ds = s.get(Dataset, did)
        ds.status, ds.n_windows, ds.composition = "ready", len(manifest), comp
        ds.datasheet, ds.path = json.loads(json.dumps(sheet, default=str)), str(out)
        payload = ds.to_dict()
    queue.publish(src.owner_id, "dataset", {"dataset": payload})


def export_bundle(ctx: Ctx) -> None:
    """A self-contained kdrive run dir for ``src/main.py train`` on the GPU host."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    did = ctx.p["dataset_id"]
    with session() as s:
        ds = s.get(Dataset, did)
        src = s.get(Source, ds.source_id)
        segs = {r.external_id: r for r in s.scalars(select(Segment).where(
            Segment.source_id == src.id))}
    if not src.video:
        raise ValueError("this source has no video: a camera model cannot be trained on it")
    run = storage.source_dir(src.owner_id, src.id)
    manifest = pq.read_table(Path(ds.path) / "manifest.parquet").to_pylist()
    arm = f"dataset{did}"
    train_rows = [{**m, "source": f"segments/{segs[m['segment']].safe_id}.npz",
                   "id": segs[m["segment"]].safe_id, "fault": "none"} for m in manifest]
    test_rows = [{**w, "source": f"segments/{segs[w['segment']].safe_id}.npz",
                  "id": segs[w["segment"]].safe_id, "kind": "clean", "split": "test",
                  "fault": "none"} for w in _window_rows(src.id, ["clean"])
                 if w["split"] == "test"]
    needed = {r["id"] for r in train_rows + test_rows}
    path = storage.bundle_dir(src.owner_id) / f"dataset{did}.tar"
    stage = storage.bundle_dir(src.owner_id) / f"dataset{did}"
    (stage / "arms").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train_rows), stage / "arms" / f"{arm}_video.parquet")
    pq.write_table(pa.Table.from_pylist(test_rows), stage / "windows_video.parquet")
    (stage / "meta.json").write_text(json.dumps({"video": True, "dataset_id": did,
                                                 "segments": sorted(needed)}))
    with tarfile.open(path, "w") as tar:
        for sub in ("arms", "windows_video.parquet", "meta.json"):
            tar.add(stage / sub, arcname=f"dataset{did}/{sub}")
        for i, sid_ in enumerate(sorted(needed)):
            tar.add(run / "segments" / f"{sid_}.npz", arcname=f"dataset{did}/segments/{sid_}.npz")
            tar.add(run / "frames" / f"{sid_}.npy", arcname=f"dataset{did}/frames/{sid_}.npy")
            ctx.progress((i + 1) / len(needed), f"packing {i + 1}/{len(needed)} segments")
    with session() as s:
        ds = s.get(Dataset, did)
        ds.datasheet = {**ds.datasheet, "bundle": {"path": str(path), "arm": arm,
                                                   "train_command": (
            f"python src/main.py train --artifacts <dir containing dataset{did}> "
            f"--run dataset{did} --arm {arm} --state video --seed 0")}}
        payload = ds.to_dict()
    queue.publish(src.owner_id, "dataset", {"dataset": payload})


def publish_model(ctx: Ctx) -> None:
    from kdrive import publish

    from .auth import decrypt

    mid = ctx.p["model_id"]
    with session() as s:
        m = s.get(Model, mid)
        user = s.get(User, m.owner_id)
        ds = s.get(Dataset, m.dataset_id) if m.dataset_id else None
        token_enc = user.hf_token_enc
    if not token_enc:
        raise ValueError("no Hugging Face token saved for this user (Models -> settings)")
    card = publish.model_card(ctx.p["repo"], m.metrics or {},
                              datasheet=ds.datasheet if ds else None,
                              recipe=ds.recipe_snapshot if ds else None,
                              ab_rows=ctx.p.get("ab_rows"))
    url = publish.publish_folder(Path(m.path), ctx.p["repo"], decrypt(token_enc), card,
                                 private=bool(ctx.p.get("private")))
    with session() as s:
        m = s.get(Model, mid)
        m.status, m.hf_repo, m.hf_url = "published", ctx.p["repo"], url
        payload = m.to_dict()
    queue.publish(payload["owner_id"], "model", {"model": payload})


HANDLERS = {f.__name__: f for f in (ingest_source, ingest_parquet, ingest_segment, calibrate,
                                    score_segments, health, build_dataset, export_bundle,
                                    publish_model)}


def on_failure(job, message: str) -> None:
    """Reflect a failed job on the object it was working for."""
    p = job.params or {}
    if job.type in {"ingest_source", "calibrate", "health"} and "source_id" in p:
        _set_source(p["source_id"], status="failed")
    if job.type == "build_dataset":
        with session() as s:
            ds = s.get(Dataset, p["dataset_id"])
            ds.status = "failed"
            ds.datasheet = {**(ds.datasheet or {}), "error": message[-2000:]}
