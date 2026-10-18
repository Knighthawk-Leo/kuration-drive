"""Platform API: auth, sources, health, recipes, datasets, models, jobs, cluster, live events.

    uvicorn kplatform.api:app        (docker compose up api)

Every endpoint is scoped to the logged-in user. Heavy work is never done here: it becomes a job
that a node agent runs in a worker container. Live updates come from Redis pub/sub
(``events:<user>``) and are forwarded to the user's WebSockets.
"""
from __future__ import annotations

import asyncio
import io
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from kdrive import causes, recipes
from kdrive.comma import load_npz
from kdrive.ego_motion import action_yaw

from . import auth, config, queue, storage
from .db import (Calibration, Dataset, Job, Model, Recipe, Segment, Source, User, Window,
                 init_db, now, session)
from .tasks import WINDOW_COLS

WEB = config.REPO_ROOT / "src" / "web"
app = FastAPI(title="kuration-drive platform")


@app.on_event("startup")
def _startup() -> None:
    for _ in range(30):
        try:
            init_db()
            return
        except Exception:
            time.sleep(1)
    init_db()


# ----------------------------------------------------------------------------- auth

def current_user(request: Request) -> int:
    token = request.cookies.get(auth.COOKIE)
    hdr = request.headers.get("authorization", "")
    if not token and hdr.lower().startswith("bearer "):
        token = hdr[7:]
    uid = auth.user_id_from_token(token)
    if uid is None:
        raise HTTPException(401, "not logged in")
    return uid


class Credentials(BaseModel):
    email: str
    password: str


def _login_response(uid: int, email: str) -> JSONResponse:
    resp = JSONResponse({"id": uid, "email": email})
    resp.set_cookie(auth.COOKIE, auth.issue_token(uid), httponly=True, samesite="lax",
                    max_age=config.JWT_TTL_S)
    return resp


@app.post("/api/auth/signup")
def signup(c: Credentials):
    email = c.email.strip().lower()
    err = auth.validate_signup(email, c.password)
    if err:
        raise HTTPException(400, err)
    with session() as s:
        if s.scalar(select(User).where(User.email == email)):
            raise HTTPException(409, "an account with this email already exists")
        u = User(email=email, password_hash=auth.hash_password(c.password))
        s.add(u)
        s.flush()
        uid = u.id
    _seed_recipes(uid)
    return _login_response(uid, email)


@app.post("/api/auth/login")
def login(c: Credentials):
    with session() as s:
        u = s.scalar(select(User).where(User.email == c.email.strip().lower()))
        if not u or not auth.verify_password(u.password_hash, c.password):
            raise HTTPException(401, "wrong email or password")
        return _login_response(u.id, u.email)


@app.post("/api/auth/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.COOKIE)
    return resp


@app.get("/api/me")
def me(uid: int = Depends(current_user)):
    with session() as s:
        u = s.get(User, uid)
        if u is None:
            raise HTTPException(401, "account no longer exists")
        return {"id": u.id, "email": u.email, "has_hf_token": bool(u.hf_token_enc)}


class HfToken(BaseModel):
    token: str = Field(min_length=8)


@app.put("/api/me/hf-token")
def set_hf_token(body: HfToken, uid: int = Depends(current_user)):
    with session() as s:
        s.get(User, uid).hf_token_enc = auth.encrypt(body.token.strip())
    return {"ok": True}


def _seed_recipes(uid: int) -> None:
    with session() as s:
        for name, spec in recipes.ARM_RECIPES.items():
            s.add(Recipe(owner_id=uid, name=name, spec=recipes.normalize(spec)))


# ----------------------------------------------------------------------------- helpers

def _own(s, model, obj_id: int, uid: int):
    obj = s.get(model, obj_id)
    if obj is None or obj.owner_id != uid:
        raise HTTPException(404, f"{model.__name__.lower()} {obj_id} not found")
    return obj


def _clean(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _enqueue(uid: int, type_: str, params: dict, **kw) -> dict:
    with session() as s:
        job = queue.create(s, uid, type_, params, **kw)
    queue.dispatch([job])
    return job.to_dict()


# ----------------------------------------------------------------------------- sources

class SourceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: str = Field(pattern="^comma2k19-(parquet|zip)$")
    uri: str
    video: bool = False
    bench: bool = True
    limit: int | None = Field(default=None, ge=1)
    routes: int | None = Field(default=None, ge=1)
    per_route: int | None = Field(default=None, ge=1)


@app.get("/api/sources")
def list_sources(uid: int = Depends(current_user)):
    with session() as s:
        rows = s.scalars(select(Source).where(Source.owner_id == uid)
                         .order_by(Source.id.desc())).all()
        counts = dict(s.execute(select(Segment.source_id, func.count()).where(
            Segment.owner_id == uid).group_by(Segment.source_id)).all())
        return [{**r.to_dict(), "n_segments": counts.get(r.id, 0)} for r in rows]


@app.post("/api/sources")
def add_source(body: SourceIn, uid: int = Depends(current_user)):
    if body.kind == "comma2k19-zip" and not (body.limit or body.routes):
        raise HTTPException(400, "zip sources need a limit or a route count on this deployment")
    opts = {k: getattr(body, k) for k in ("video", "bench", "limit", "routes", "per_route")
            if getattr(body, k) is not None}
    with session() as s:
        src = Source(owner_id=uid, name=body.name, kind=body.kind, uri=body.uri, options=opts)
        s.add(src)
        s.flush()
        job = queue.create(s, uid, "ingest_source", {"source_id": src.id}, cpus=1, mem_gb=1)
        out = src.to_dict()
    queue.dispatch([job])
    return {"source": out, "job": job.to_dict()}


MAX_UPLOAD_BYTES = 4 * 1024**3        # 4 GB
MAX_UPLOAD_SEGMENTS = 60              # a laptop-sized upload; bigger sets go in by path


def _check_upload(path: Path, suffix: str) -> tuple[bool, int]:
    """Validate an uploaded source file -> (has_video, recordings). Raises HTTPException(400)."""
    if suffix == ".zip":
        import zipfile

        from kdrive.comma import zip_segments
        if not zipfile.is_zipfile(path):
            raise HTTPException(400, "not a valid zip file")
        with zipfile.ZipFile(path) as zf:
            n = len(zip_segments(zf))
        if n == 0:
            raise HTTPException(400, "no comma2k19 recordings found: expected folders like "
                                     "<dongle>|<route>/<segment>/ with video.hevc and "
                                     "global_pose/frame_times")
        if n > MAX_UPLOAD_SEGMENTS:
            raise HTTPException(400, f"{n} recordings is more than this deployment accepts by "
                                     f"upload ({MAX_UPLOAD_SEGMENTS}); add it by path instead")
        return True, n
    import pyarrow.parquet as pq
    try:
        f = pq.ParquetFile(path)
    except Exception as e:
        raise HTTPException(400, f"not a readable parquet file: {e}") from e
    if not {"segment_id", "log"} <= set(f.schema_arrow.names):
        raise HTTPException(400, "not a comma2k19 demo parquet (needs segment_id and log columns)")
    return False, f.metadata.num_rows


@app.post("/api/sources/upload")
async def upload_source(name: str = Form(...), bench: bool = Form(True),
                        file: UploadFile = File(...), uid: int = Depends(current_user)):
    """Upload a comma2k19 zip (video + logs) or demo parquet (logs only) and ingest it."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".zip", ".parquet"}:
        raise HTTPException(400, "upload a comma2k19 .zip or a demo .parquet file")
    with session() as s:
        src = Source(owner_id=uid, name=name.strip() or Path(file.filename).stem,
                     kind="comma2k19-zip" if suffix == ".zip" else "comma2k19-parquet",
                     uri="", options={"bench": bench, "uploaded": file.filename}, status="uploading")
        s.add(src)
        s.flush()
        sid = src.id
    path = storage.upload_dir(uid) / f"source{sid}{suffix}"
    try:
        size = 0
        with path.open("wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "file larger than 4 GB")
                fh.write(chunk)
        video, n = _check_upload(path, suffix)
    except Exception:
        path.unlink(missing_ok=True)
        with session() as s:
            s.delete(s.get(Source, sid))
        raise
    with session() as s:
        src = s.get(Source, sid)
        src.uri, src.status = str(path), "queued"
        src.options = {**src.options, "video": video, "size_mb": round(size / 1e6, 1)}
        job = queue.create(s, uid, "ingest_source", {"source_id": sid}, cpus=1, mem_gb=1)
        out = src.to_dict()
    queue.dispatch([job])
    return {"source": out, "job": job.to_dict(), "recordings": n}


@app.get("/api/sources/{sid}")
def get_source(sid: int, uid: int = Depends(current_user)):
    with session() as s:
        src = _own(s, Source, sid, uid)
        jobs = s.scalars(select(Job).where(Job.owner_id == uid).order_by(Job.id.desc())
                         .limit(400)).all()
        mine = [j.to_dict() for j in jobs if (j.params or {}).get("source_id") == sid]
        out = src.to_dict()
        # only the latest attempt (since the last (re-)ingest) counts towards status and progress
        latest = [j for j in mine if j["created_at"] >= (src.stats or {}).get("started", "")]
        status = defaultdict(int)
        for j in latest:
            status[j["status"]] += 1
        if src.status not in {"ready", "failed"} and any(j["status"] == "failed" for j in latest):
            out["status"] = "failed"
        return _clean({**out, "jobs": mine[:60], "job_counts": dict(status)})


@app.post("/api/sources/{sid}/reingest")
def reingest(sid: int, uid: int = Depends(current_user)):
    """Start the source's pipeline again (after a failure or a code fix)."""
    with session() as s:
        src = _own(s, Source, sid, uid)
        busy = s.scalar(select(func.count()).select_from(Job).where(
            Job.owner_id == uid, Job.status.in_(["waiting", "queued", "claimed", "running"]),
            Job.params["source_id"].as_integer() == sid))
        if busy:
            raise HTTPException(409, f"{busy} job(s) of this source are still active")
        # jobs older than this no longer decide the source's status
        src.status, src.stats = "queued", {"started": now().isoformat()}
    return _enqueue(uid, "ingest_source", {"source_id": sid}, cpus=1, mem_gb=1)


@app.get("/api/sources/{sid}/segments")
def segments(sid: int, uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Source, sid, uid)
        rows = s.scalars(select(Segment).where(Segment.source_id == sid)
                         .order_by(Segment.recorded_at, Segment.external_id)).all()
        return _clean([r.to_dict() for r in rows])


@app.get("/api/sources/{sid}/health")
def health(sid: int, uid: int = Depends(current_user)):
    with session() as s:
        src = _own(s, Source, sid, uid)
        rows = s.scalars(select(Segment).where(Segment.source_id == sid)).all()
    by_vehicle_day: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    lag_trend: dict = defaultdict(list)
    for r in rows:
        day = (r.recorded_at or "")[:10] or "unknown"
        by_vehicle_day[r.vehicle][day][r.cause or "pending"] += 1
        if r.median_lag_s is not None:
            lag_trend[r.vehicle].append({"t": r.recorded_at, "lag": r.median_lag_s,
                                         "corr": r.median_corr, "segment": r.external_id})
    st = src.stats or {}
    return _clean({"source": src.to_dict(), "verdicts": st.get("verdicts", {}),
                   "causes": st.get("causes", {}), "cause_help": causes.CAUSES,
                   "detection": st.get("detection", []),
                   "cause_confusion": st.get("cause_confusion", {}),
                   "thresholds": st.get("thresholds"),
                   "vehicles": {v: {d: dict(c) for d, c in days.items()}
                                for v, days in by_vehicle_day.items()},
                   "lag_trend": {v: sorted(x, key=lambda e: e["t"] or "") for v, x in
                                 lag_trend.items()}})


@app.get("/api/sources/{sid}/segments/{seg_id}/trace")
def trace(sid: int, seg_id: int, variant: str = "clean", step: int = 2,
          uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Source, sid, uid)
        seg = s.get(Segment, seg_id)
        if seg is None or seg.source_id != sid:
            raise HTTPException(404)
        wins = s.scalars(select(Window).where(Window.segment_id == seg_id,
                                              Window.variant == variant)).all()
        flow_cal = s.scalars(select(Calibration).where(Calibration.source_id == sid,
                                                       Calibration.kind == "flow")).first()
    run = storage.source_dir(uid, sid)
    path = run / "segments" / f"{seg.safe_id}.npz" if variant == "clean" else \
        run / "faulty" / f"{seg.safe_id}__{variant}.npz"
    if not path.exists():
        raise HTTPException(404, "segment data not available yet")
    d, extra = load_npz(path)
    sl = slice(None, None, max(1, min(step, 20)))
    out = {"t": (np.arange(len(d)) / 20.0)[sl].round(2).tolist(),
           "action_yaw_deg_s": np.degrees(action_yaw(d.steer_deg, d.speed_mps))[sl].tolist(),
           "imu_yaw_deg_s": np.degrees(d.yaw_rate)[sl].tolist(),
           "events": {k: extra[k][sl].tolist() for k in ("curve", "lane_change", "hard_brake")
                      if k in extra},
           "windows": [{k: getattr(w, k) for k in ("start", "end", "ego_corr", "ego_lag_s",
                                                   "ego_measured")} for w in wins],
           "has_frames": (run / "frames" / f"{seg.safe_id}.npy").exists(), "n_frames": len(d)}
    flow = run / "flow" / f"{seg.safe_id}.npy"
    if flow.exists() and flow_cal:
        out["flow_yaw_deg_s"] = np.degrees(np.load(flow) / flow_cal.params["px_per_rad"])[sl].tolist()
    return _clean(out)


@app.get("/api/sources/{sid}/segments/{seg_id}/preview.png")
def preview_png(sid: int, seg_id: int, uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Source, sid, uid)
        seg = s.get(Segment, seg_id)
    p = storage.source_dir(uid, sid) / "previews" / f"{seg.safe_id}.png"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


@app.get("/api/sources/{sid}/segments/{seg_id}/frame/{i}.jpg")
def frame_jpg(sid: int, seg_id: int, i: int, uid: int = Depends(current_user)):
    import cv2
    with session() as s:
        _own(s, Source, sid, uid)
        seg = s.get(Segment, seg_id)
    p = storage.source_dir(uid, sid) / "frames" / f"{seg.safe_id}.npy"
    if not p.exists():
        raise HTTPException(404)
    arr = np.load(p, mmap_mode="r")
    if not 0 <= i < len(arr):
        raise HTTPException(404)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(arr[i]), cv2.COLOR_RGB2BGR))
    return Response(buf.tobytes(), media_type="image/jpeg")


# ----------------------------------------------------------------------------- recipes

class RecipeIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    spec: dict


@app.get("/api/recipes")
def list_recipes(uid: int = Depends(current_user)):
    with session() as s:
        return [r.to_dict() for r in s.scalars(select(Recipe).where(Recipe.owner_id == uid)
                                               .order_by(Recipe.id))]


def _validated(spec: dict, name: str) -> dict:
    try:
        return recipes.normalize({**spec, "name": name})
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/recipes")
def create_recipe(body: RecipeIn, uid: int = Depends(current_user)):
    spec = _validated(body.spec, body.name)
    with session() as s:
        r = Recipe(owner_id=uid, name=body.name, spec=spec)
        s.add(r)
        s.flush()
        return r.to_dict()


@app.put("/api/recipes/{rid}")
def update_recipe(rid: int, body: RecipeIn, uid: int = Depends(current_user)):
    spec = _validated(body.spec, body.name)
    with session() as s:
        r = _own(s, Recipe, rid, uid)
        r.name, r.spec, r.version = body.name, spec, r.version + 1
        return r.to_dict()


class PreviewIn(BaseModel):
    source_id: int
    spec: dict


@app.post("/api/recipes/preview")
def preview_recipe(body: PreviewIn, uid: int = Depends(current_user)):
    spec = _validated(body.spec, body.spec.get("name") or "preview")
    with session() as s:
        src = _own(s, Source, body.source_id, uid)
        segs = {r.id: r for r in s.scalars(select(Segment).where(Segment.source_id == src.id))}
        th = (src.stats or {}).get("thresholds")
        cols = [getattr(Window, c) for c in ("segment_id", "start", *WINDOW_COLS)]
        rows = s.execute(select(*cols).where(Window.source_id == src.id,
                                             Window.variant == "clean")).all()
    if not rows or not th:
        raise HTTPException(409, "this source is not scored yet")
    names = ("segment_id", "start", *WINDOW_COLS)
    wins = []
    for r in rows:
        d = dict(zip(names, r))
        seg = segs[d["segment_id"]]
        if spec["split"] == "pool" and seg.split != "pool":
            continue
        d.update(segment=seg.external_id, source=seg.safe_id)
        wins.append(d)
    verdict_of = {seg.external_id: seg.verdict for seg in segs.values()}
    return _clean(recipes.preview(spec, wins, verdict_of, th))


# ----------------------------------------------------------------------------- datasets

class DatasetIn(BaseModel):
    recipe_id: int
    source_id: int
    name: str | None = None


@app.get("/api/datasets")
def list_datasets(uid: int = Depends(current_user)):
    with session() as s:
        return _clean([d.to_dict() for d in s.scalars(select(Dataset).where(
            Dataset.owner_id == uid).order_by(Dataset.id.desc()))])


@app.post("/api/datasets")
def build_dataset(body: DatasetIn, uid: int = Depends(current_user)):
    with session() as s:
        rec = _own(s, Recipe, body.recipe_id, uid)
        src = _own(s, Source, body.source_id, uid)
        if src.status != "ready":
            raise HTTPException(409, "source is not ready yet")
        ds = Dataset(owner_id=uid, source_id=src.id, recipe_id=rec.id,
                     name=body.name or f"{rec.name} · {src.name}", recipe_snapshot=rec.spec)
        s.add(ds)
        s.flush()
        job = queue.create(s, uid, "build_dataset", {"dataset_id": ds.id},
                           cpus=2 if src.video else 1, mem_gb=3)
        out = ds.to_dict()
    queue.dispatch([job])
    return {"dataset": out, "job": job.to_dict()}


@app.get("/api/datasets/{did}")
def get_dataset(did: int, uid: int = Depends(current_user)):
    with session() as s:
        return _clean(_own(s, Dataset, did, uid).to_dict())


@app.get("/api/datasets/{did}/files/{name}")
def dataset_file(did: int, name: str, uid: int = Depends(current_user)):
    if name not in {"manifest.parquet", "datasheet.json"}:
        raise HTTPException(404)
    with session() as s:
        ds = _own(s, Dataset, did, uid)
    if not ds.path:
        raise HTTPException(409, "dataset not built yet")
    return FileResponse(storage.owned(uid, Path(ds.path) / name), filename=f"dataset{did}-{name}")


@app.post("/api/datasets/{did}/bundle")
def make_bundle(did: int, uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Dataset, did, uid)
    return _enqueue(uid, "export_bundle", {"dataset_id": did}, cpus=1, mem_gb=1)


@app.get("/api/datasets/{did}/bundle.tar")
def download_bundle(did: int, uid: int = Depends(current_user)):
    p = storage.bundle_dir(uid) / f"dataset{did}.tar"
    if not p.exists():
        raise HTTPException(404, "export the training bundle first")
    return FileResponse(p, filename=p.name)


# ----------------------------------------------------------------------------- models

@app.get("/api/models")
def list_models(uid: int = Depends(current_user)):
    with session() as s:
        return _clean([m.to_dict() for m in s.scalars(select(Model).where(
            Model.owner_id == uid).order_by(Model.id.desc()))])


@app.post("/api/models/upload")
async def upload_model(name: str = Form(...), dataset_id: int | None = Form(None),
                       file: UploadFile = File(...), uid: int = Depends(current_user)):
    """A .tar/.tar.gz of a trained model dir (weights + config.json + metrics.json)."""
    data = await file.read()
    if len(data) > 1_000_000_000:
        raise HTTPException(413, "model archive larger than 1 GB")
    with session() as s:
        if dataset_id:
            _own(s, Dataset, dataset_id, uid)
        m = Model(owner_id=uid, dataset_id=dataset_id, name=name)
        s.add(m)
        s.flush()
        mid = m.id
    out = storage.model_dir(uid, mid)
    try:
        return _store_model(mid, out, data)
    except Exception:
        # all-or-nothing: no half-registered model rows or files
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        with session() as s:
            s.delete(s.get(Model, mid))
        raise


def _store_model(mid: int, out: Path, data: bytes) -> dict:
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                fname = Path(member.name).name    # flatten; never trust archive paths
                if fname.split(".")[-1] not in {"safetensors", "bin", "json", "md", "png", "csv"}:
                    continue
                (out / fname).write_bytes(tar.extractfile(member).read())
    except tarfile.TarError as e:
        raise HTTPException(400, f"not a tar archive: {e}") from e
    if not any(out.glob("*.safetensors")) and not any(out.glob("*.bin")):
        raise HTTPException(400, "archive has no model.safetensors / pytorch_model.bin")
    metrics = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() \
        else {}
    with session() as s:
        m = s.get(Model, mid)
        m.metrics, m.path, m.status = metrics, str(out), "uploaded"
        return _clean(m.to_dict())


class PublishIn(BaseModel):
    repo: str = Field(pattern=r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
    private: bool = False


@app.post("/api/models/{mid}/publish")
def publish_model(mid: int, body: PublishIn, uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Model, mid, uid)
        if not s.get(User, uid).hf_token_enc:
            raise HTTPException(409, "save a Hugging Face write token first")
    return _enqueue(uid, "publish_model", {"model_id": mid, "repo": body.repo,
                                           "private": body.private}, cpus=1, mem_gb=1)


# ----------------------------------------------------------------------------- jobs, cluster

@app.get("/api/jobs")
def list_jobs(limit: int = 100, uid: int = Depends(current_user)):
    with session() as s:
        return [j.to_dict() for j in s.scalars(select(Job).where(Job.owner_id == uid)
                                               .order_by(Job.id.desc()).limit(min(limit, 500)))]


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: int, uid: int = Depends(current_user)):
    if not queue.cancel(jid, uid):
        raise HTTPException(409, "only waiting or queued jobs can be cancelled")
    return {"ok": True}


@app.get("/api/jobs/{jid}/log")
def job_log(jid: int, uid: int = Depends(current_user)):
    with session() as s:
        _own(s, Job, jid, uid)
    p = storage.log_path(uid, jid)
    return Response(p.read_text(errors="replace")[-20000:] if p.exists() else "(no log yet)",
                    media_type="text/plain")


@app.get("/api/cluster")
def cluster(uid: int = Depends(current_user)):
    r = queue.redis()
    nodes = [r.hgetall(k) for k in r.scan_iter(config.NODE_KEY.format("*"))]
    with session() as s:
        mine = dict(s.execute(select(Job.status, func.count()).where(Job.owner_id == uid)
                              .group_by(Job.status)).all())
        running = s.scalars(select(Job).where(Job.status.in_(["claimed", "running"]))).all()
    return {"nodes": nodes,
            "queues": {q: r.llen(config.QUEUE_KEY.format(q)) for q in ("cpu", "gpu")},
            "my_jobs": mine, "running": [
                {"id": j.id, "type": j.type, "node": j.node, "mine": j.owner_id == uid,
                 "progress": j.progress, "message": j.message if j.owner_id == uid else ""}
                for j in running]}


# ----------------------------------------------------------------------------- live events

@app.websocket("/ws")
async def ws(socket: WebSocket):
    uid = auth.user_id_from_token(socket.cookies.get(auth.COOKIE))
    if uid is None:
        await socket.close(code=4401)
        return
    await socket.accept()
    import redis.asyncio as aioredis
    r = aioredis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    pubsub = r.pubsub()
    await pubsub.subscribe(config.EVENTS_KEY.format(uid))
    try:
        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                await socket.send_text(msg["data"])
            try:   # notice client disconnects promptly
                await asyncio.wait_for(socket.receive_text(), timeout=0.01)
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        await pubsub.unsubscribe()
        await r.aclose()


# ----------------------------------------------------------------------------- web

@app.get("/")
def index():
    return FileResponse(WEB / "platform" / "index.html")


@app.get("/explorer")
def explorer_redirect():
    return RedirectResponse("/explorer/")


def _mount_explorer() -> None:
    """The CLI-run explorer (artifacts/ + results/, e.g. the A6000 chunk1 run) under /explorer/."""
    from kdrive.webapp import app as explorer
    app.mount("/explorer", explorer)


_mount_explorer()
app.mount("/static", StaticFiles(directory=WEB), name="static")
