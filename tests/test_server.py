from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openmotionlabel.markerset.match import best_markerset
from openmotionlabel.server import COOKIE, Session, create_app
from openmotionlabel.server.app import frame_ancestor

TOKEN = "test-token"


@pytest.fixture
def root(make_c3d: Callable[..., Path], tmp_path: Path) -> Path:
    make_c3d("root/trial.c3d", gaps={0: [(30, 40)]})
    make_c3d("root/sub/unlabeled.c3d", labels=["*0", "*1", "*2"], angle_outputs=(), events=())
    (tmp_path / "root" / "notes.txt").write_text("not a trial")
    (tmp_path / "secret.c3d").write_bytes(b"outside the root")
    return tmp_path / "root"


@pytest.fixture
def client(root: Path, tmp_path: Path) -> TestClient:
    app = create_app(Session(root), TOKEN, web_dir=tmp_path / "no-ui")
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    assert client.post("/api/auth", json={"token": TOKEN}).status_code == 204
    return client


def points_of(client: TestClient, trial_id: str) -> np.ndarray:
    response = client.get(f"/api/trials/{trial_id}/points")
    shape = tuple(int(n) for n in response.headers["x-oml-shape"].split(","))
    return np.frombuffer(response.content, dtype="<f4").reshape(shape)


# ---------------------------------------------------------------- security


def test_api_needs_the_token(root: Path, tmp_path: Path) -> None:
    client = TestClient(
        create_app(Session(root), TOKEN, web_dir=None), base_url="http://127.0.0.1:8765"
    )
    assert client.get("/api/info").status_code == 401
    assert client.post("/api/auth", json={"token": "wrong"}).status_code == 403
    response = client.post("/api/auth", json={"token": TOKEN})
    assert response.status_code == 204
    cookie = response.headers["set-cookie"]
    assert f"{COOKIE}=" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert client.get("/api/info").status_code == 200


@pytest.mark.parametrize("base_url", ["http://evil.example", "http://127.0.0.1.evil.example:8765"])
def test_foreign_host_headers_are_refused(root: Path, base_url: str) -> None:
    client = TestClient(create_app(Session(root), TOKEN, web_dir=None), base_url=base_url)
    assert client.get("/").status_code == 403
    assert client.post("/api/auth", json={"token": TOKEN}).status_code == 403


def test_localhost_names_are_accepted(root: Path) -> None:
    for base_url in ("http://localhost:8765", "http://[::1]:8765"):
        client = TestClient(create_app(Session(root), TOKEN, web_dir=None), base_url=base_url)
        assert client.get("/").status_code == 200


def test_a_proxy_can_send_the_token_as_a_bearer_header(root: Path) -> None:
    """Behind a reverse proxy the token travels in a header, so the browser never holds it."""
    client = TestClient(
        create_app(Session(root), TOKEN, web_dir=None), base_url="http://localhost:8765"
    )
    assert client.get("/api/info", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/api/info", headers={"Authorization": f"bearer  {TOKEN} "}).status_code == 200
    for wrong in ("Bearer nope", f"Basic {TOKEN}", TOKEN, "Bearer", "Bearer tökén".encode("latin-1")):
        refused = client.get("/api/info", headers={"Authorization": wrong})
        assert refused.status_code == 401 and refused.headers["www-authenticate"] == "Bearer"
    assert client.post("/api/auth", json={"token": "tökén"}).status_code == 403
    assert client.cookies.get(COOKIE) is None


def test_pages_may_not_be_framed_unless_origins_are_allowed(root: Path) -> None:
    default = TestClient(create_app(Session(root), TOKEN, web_dir=None), base_url="http://localhost")
    response = default.get("/")
    assert response.headers["x-frame-options"] == "DENY"
    assert "content-security-policy" not in response.headers
    ancestors = ["self", "https://Portal.Example.org:8443/", "https://*.example.org", "'self'"]
    framed = TestClient(
        create_app(Session(root), TOKEN, web_dir=None, frame_ancestors=ancestors),
        base_url="http://localhost",
    )
    for path in ("/", "/api/info"):  # the API's refusal too
        response = framed.get(path)
        assert "x-frame-options" not in response.headers
        assert response.headers["content-security-policy"] == (
            "frame-ancestors 'self' https://portal.example.org:8443 https://*.example.org"
        )


@pytest.mark.parametrize(
    "value",
    ["*", "https://a.example.org; script-src *", "https://a.example.org/path", "javascript:x",
     "ftp://a.example.org", "https://", "https://a b.org", "'unsafe-inline'", ""],
)
def test_frame_ancestors_must_be_origins(value: str) -> None:
    with pytest.raises(ValueError, match="not an origin"):
        frame_ancestor(value)


def test_uploads_and_pycgm2_can_be_turned_off(root: Path) -> None:
    session = Session(root)
    client = TestClient(
        create_app(session, TOKEN, web_dir=None, uploads=False, pycgm2=False),
        base_url="http://localhost",
    )
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    info = client.get("/api/info").json()
    assert info["uploads"]["enabled"] is False and info["pycgm2"] == {"enabled": False}
    upload = client.post("/api/uploads", params={"subject": "S1", "session": "M0", "name": "a.c3d"})
    assert upload.status_code == 403 and "turned off" in upload.json()["detail"]
    status = client.get("/api/pycgm2", params={"refresh": True}).json()
    assert status["available"] is False and "turned off" in status["reason"]
    trial_id = client.post("/api/trials", json={"path": "trial.c3d"}).json()["id"]
    for action in ("check", "fill", "events"):
        refused = client.post(f"/api/trials/{trial_id}/cgm/{action}", json={})
        assert refused.status_code == 403 and "turned off" in refused.json()["detail"]
    assert session._bridge is None  # pyCGM2 was never looked for
    assert not list(root.rglob("a.c3d"))


def test_uploads_and_pycgm2_are_on_by_default(client: TestClient) -> None:
    info = client.get("/api/info").json()
    assert info["uploads"]["enabled"] is True and info["pycgm2"] == {"enabled": True}


def test_paths_outside_the_root_are_refused(client: TestClient) -> None:
    assert client.get("/api/files", params={"dir": ".."}).status_code == 403
    assert client.get("/api/files", params={"dir": "sub/../.."}).status_code == 403
    assert client.post("/api/trials", json={"path": "../secret.c3d"}).status_code == 403
    assert client.post("/api/trials", json={"path": "notes.txt"}).status_code == 404


# ---------------------------------------------------------------- data manager


def test_folder_listing_with_file_status(client: TestClient) -> None:
    listing = client.get("/api/files").json()
    assert listing["path"] == "" and listing["parent"] is None
    assert [f["name"] for f in listing["folders"]] == ["sub"]
    assert [f["name"] for f in listing["files"]] == ["trial.c3d"]
    info = listing["files"][0]["info"]
    assert info["status"] == "partial" and info["frames"] == 120 and info["events"] == 3
    sub = client.get("/api/files", params={"dir": "sub"}).json()
    assert sub["parent"] == "" and sub["files"][0]["info"]["status"] == "unlabeled"


def test_info_lists_marker_sets(client: TestClient) -> None:
    info = client.get("/api/info").json()
    assert {"pig_full", "cgm24_full"} <= {m["name"] for m in info["markersets"]}


# ---------------------------------------------------------------- trials


def test_open_trial_metadata_points_and_tracklets(client: TestClient) -> None:
    meta = client.post("/api/trials", json={"path": "trial.c3d"}).json()
    assert (
        meta["frames"] == 120 and meta["point_rate"] == 100.0 and meta["markerset"] == "pig_lower"
    )
    assert len(meta["channels"]) == 10  # 8 markers + 2 unlabeled; model outputs are not shown
    assert meta["labels"][:4] == ["LASI", "RASI", "LPSI", "RPSI"]
    assert [e["index"] for e in meta["events"]] == [25, 80, 55]
    points = points_of(client, meta["id"])
    assert points.shape == (120, 10, 3)
    assert np.isnan(points[30:40, 0]).all() and not np.isnan(points[:30, 0]).any()
    tracklets = client.get(f"/api/trials/{meta['id']}/tracklets").json()
    assert tracklets["channel"].count(0) == 2  # the gap splits channel 0
    assert client.post("/api/trials", json={"path": "trial.c3d"}).json()["id"] == meta["id"]


def test_force_plate_endpoints(client: TestClient) -> None:
    trial_id = client.post("/api/trials", json={"path": "trial.c3d"}).json()["id"]
    meta = client.get(f"/api/trials/{trial_id}/forceplates").json()
    assert (
        len(meta["plates"]) == 1
        and meta["plates"][0]["type"] == 2
        and meta["plates"][0]["has_data"]
    )
    assert np.allclose(meta["plates"][0]["center"], [250.0, 200.0, 0.0])
    response = client.get(f"/api/trials/{trial_id}/forceplates/data")
    assert response.headers["x-oml-shape"] == "1,120,10"
    data = np.frombuffer(response.content, dtype="<f4").reshape(1, 120, 10)
    assert np.isfinite(data[0, :, :6]).all()


def test_marker_set_endpoints(client: TestClient) -> None:
    ms = client.get("/api/markersets/pig_full").json()
    assert ms["name"] == "PiG full body" and ["LASI", "RASI"] in ms["sticks"]
    assert client.get("/api/markersets/nope").status_code == 404
    trial_id = client.post("/api/trials", json={"path": "trial.c3d"}).json()["id"]
    meta = client.put(f"/api/trials/{trial_id}/markerset", json={"name": "cgm24_full"}).json()
    assert meta["markerset"] == "cgm24_full" and "LFMH" in meta["labels"]
    assert client.get("/api/trials/unknown").status_code == 404


def test_missing_ui_page(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "npm run build" in page.text


def test_built_ui_is_served(root: Path, tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>OpenMotionLabel UI</title>")
    (web / "assets").mkdir()
    (web / "assets" / "index-abc123.js").write_text("console.log(1)")
    client = TestClient(
        create_app(Session(root), TOKEN, web_dir=web), base_url="http://127.0.0.1:8765"
    )
    page = client.get("/")
    assert "OpenMotionLabel UI" in page.text
    # Pages are revalidated, so an upgrade never leaves the browser on stale asset names.
    assert page.headers["cache-control"] == "no-cache"
    asset = client.get("/assets/index-abc123.js")
    assert asset.status_code == 200 and "immutable" in asset.headers["cache-control"]


def test_best_markerset() -> None:
    cgm24_static = [
        "LASI",
        "RASI",
        "LPSI",
        "RPSI",
        "LTHI",
        "LTHAP",
        "LTHAD",
        "LKNE",
        "LKNM",
        "LFMH",
        "LVMH",
        "LSMH",
    ]
    assert best_markerset(cgm24_static) == "cgm24_lower"
    assert best_markerset([*cgm24_static, "LFHD", "RFHD", "C7"]) == "cgm24_full"
    assert best_markerset(["LASI", "RASI", "LFHD", "RFHD"]) == "pig_full"
    assert best_markerset([], ["pyCGM2-FullBody_CGM24"]) == "cgm24_full"
    assert best_markerset([], ["PlugInGait"]) == "pig_full"
    assert best_markerset(["LASI", "RASI"], ["pyCGM2-FullBody_CGM24"]) == "cgm24_full"
