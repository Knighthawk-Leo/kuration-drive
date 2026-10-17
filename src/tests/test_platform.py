"""Platform logic without services: SQLite for Postgres, an in-memory stand-in for Redis."""
import json

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("argon2")
pytest.importorskip("jwt")

from kplatform import auth, db, queue  # noqa: E402
from kplatform.db import Job, User  # noqa: E402


class FakeRedis:
    def __init__(self):
        self.lists, self.published = {}, []

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(str(value))

    def lpop(self, key):
        items = self.lists.get(key) or []
        return items.pop(0) if items else None

    def publish(self, channel, data):
        self.published.append((channel, json.loads(data)))


@pytest.fixture()
def env(tmp_path):
    db.engine(f"sqlite:///{tmp_path}/t.db")
    db.init_db()
    fake = FakeRedis()
    queue.set_redis(fake)
    with db.session() as s:
        u = User(email="a@b.co", password_hash="x")
        s.add(u)
        s.flush()
        uid = u.id
    return fake, uid


def test_dag_releases_dependents_only_when_all_deps_done(env):
    fake, uid = env
    with db.session() as s:
        a = queue.create(s, uid, "ingest_parquet", {})
        b = queue.create(s, uid, "ingest_parquet", {})
        c = queue.create(s, uid, "calibrate", {}, deps=[a.id, b.id])
    queue.dispatch([a, b, c])
    assert fake.lists["kq:cpu"] == [str(a.id), str(b.id)]
    assert c.status == "waiting"

    assert queue.claim(a.id, "n1") is not None
    assert queue.claim(a.id, "n2") is None          # claims are atomic
    queue.finish(a.id, True)
    with db.session() as s:
        assert s.get(Job, c.id).status == "waiting"
    queue.finish(b.id, True)
    with db.session() as s:
        assert s.get(Job, c.id).status == "queued"
    assert fake.lists["kq:cpu"][-1] == str(c.id)
    assert any(ch == f"events:{uid}" for ch, _ in fake.published)


def test_failure_cascades_down_the_dag(env):
    _, uid = env
    with db.session() as s:
        a = queue.create(s, uid, "calibrate", {})
        b = queue.create(s, uid, "score_segments", {}, deps=[a.id])
        c = queue.create(s, uid, "health", {}, deps=[b.id])
    queue.finish(a.id, False, "boom")
    with db.session() as s:
        assert [s.get(Job, j).status for j in (a.id, b.id, c.id)] == ["failed"] * 3


def test_requeue_is_bounded(env):
    fake, uid = env
    with db.session() as s:
        j = queue.create(s, uid, "score_segments", {})
        j.attempts = 3
    queue.requeue(j.id, "worker crashed", max_attempts=3)
    with db.session() as s:
        assert s.get(Job, j.id).status == "failed"


def test_auth_roundtrip():
    h = auth.hash_password("correct horse")
    assert auth.verify_password(h, "correct horse") and not auth.verify_password(h, "nope")
    assert auth.user_id_from_token(auth.issue_token(42)) == 42
    assert auth.user_id_from_token("garbage") is None
    assert auth.validate_signup("bad", "longenough") and auth.validate_signup("a@b.co", "short")
    assert auth.decrypt(auth.encrypt("hf_secret")) == "hf_secret"


def test_causes_name_the_fault():
    from kdrive import causes
    from kdrive.verdicts import verdict_for

    th = {"tau_corr": 0.7, "tau_lag": 0.15, "min_measured": 3, "lag_center": -0.1}
    p = {k: th[k] for k in ("tau_corr", "tau_lag", "min_measured", "lag_center")}
    base = {"ego_measured": 1, "ego_peak_corr": 0.9, "ego_gain": 1.0, "ego_action_std": 0.02}
    cases = {
        "ok": dict(ego_corr=0.9, ego_lag_s=-0.1),
        "clock_desync": dict(ego_corr=0.5, ego_lag_s=0.4),
        "reversed_sensor": dict(ego_corr=-0.9, ego_lag_s=0.3, ego_gain=-1.0, ego_peak_corr=0.1),
        "stuck_sensor": dict(ego_corr=0.1, ego_lag_s=0.0, ego_action_std=0.0005),
    }
    for want, w in cases.items():
        ws = [{**base, **w}] * 5
        assert causes.classify(ws, verdict_for(ws, **p), th)[0] == want, want


def test_recipe_preview_is_what_the_build_selects():
    from kdrive import recipes

    wins = [{"segment": f"s{i % 10}", "source": f"s{i % 10}", "start": i, "ego_measured": 1,
             "ego_corr": 0.9, "curve_rate": float(i % 13 == 0), "lane_rate": 0.0,
             "brake_rate": float(i % 50 == 0), "yaw_abs_mean": (i % 13 == 0) * 0.08 + 0.002}
            for i in range(500)]
    verdict_of = {f"s{i}": "INCONSISTENT" if i == 3 else "CONSISTENT" for i in range(10)}
    curated = recipes.preview(recipes.ARM_RECIPES["curated"], wins, verdict_of, {})
    assert curated["recipe"]["flagged_pct"] == 0 and curated["random"]["flagged_pct"] > 0
    assert curated["recipe"]["curve_pct"] > curated["random"]["curve_pct"]
    with pytest.raises(ValueError):
        recipes.normalize({"name": "x", "mix": {"mode": "chaos"}})


def test_nan_is_stored_as_null(env):
    from kplatform.db import Model
    _, uid = env
    with db.session() as s:
        m = Model(owner_id=uid, name="m", metrics={"mae_curve_deg": float("nan"), "ok": 1.5})
        s.add(m)
        s.flush()
        mid = m.id
    with db.session() as s:
        assert s.get(Model, mid).metrics == {"mae_curve_deg": None, "ok": 1.5}
