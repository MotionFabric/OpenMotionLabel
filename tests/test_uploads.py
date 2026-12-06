"""Uploading C3D files (``POST /api/uploads``) and reaching the server through a tunnel's host
name (``create_app(public_hosts=...)``)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmotionlabel.server import Session, create_app
from openmotionlabel.server.app import COOKIE, public_host
from openmotionlabel.server.uploads import UploadError, clean_name

TOKEN = "test-token"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def c3d_bytes(make_c3d: Callable[..., Path]) -> bytes:
    return make_c3d("source/trial.c3d").read_bytes()


def connect(root: Path, tmp_path: Path, **options: Any) -> TestClient:
    app = create_app(Session(root), TOKEN, web_dir=tmp_path / "no-ui", **options)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    assert client.post("/api/auth", json={"token": TOKEN}).status_code == 204
    return client


@pytest.fixture
def client(root: Path, tmp_path: Path) -> TestClient:
    return connect(root, tmp_path)


def upload(
    client: TestClient,
    content: bytes,
    *,
    subject: str = "S01",
    session: str = "M0",
    name: str = "walk 01.c3d",
    overwrite: bool = False,
) -> Any:
    return client.post(
        "/api/uploads",
        params={
            "subject": subject,
            "session": session,
            "name": name,
            "overwrite": overwrite,
        },
        content=content,
        headers={"Content-Type": "application/octet-stream"},
    )


def everything_in(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def test_statics_and_dynamic_trials_go_to_their_session_folder(
    client: TestClient, root: Path, c3d_bytes: bytes
) -> None:
    static = upload(client, c3d_bytes, name="S01 Cal 01.c3d")
    assert static.status_code == 201, static.text
    body = static.json()
    assert body["path"] == "S01/M0/S01 Cal 01.c3d" and body["folder"] == "S01/M0"
    assert body["replaced"] is False
    assert body["size"] == len(c3d_bytes) and body["info"]["frames"] == 120
    walk = upload(client, c3d_bytes, name="walk 01.c3d")
    assert walk.json()["path"] == "S01/M0/walk 01.c3d"
    assert (root / "S01" / "M0" / "walk 01.c3d").read_bytes() == c3d_bytes
    session = client.get("/api/files", params={"dir": "S01/M0"}).json()
    assert session["folders"] == []
    assert [f["name"] for f in session["files"]] == ["S01 Cal 01.c3d", "walk 01.c3d"]
    assert all("info" in f for f in session["files"])
    # a second session of the same subject
    assert upload(client, c3d_bytes, session="M6").status_code == 201
    assert [
        f["name"] for f in client.get("/api/files", params={"dir": "S01"}).json()["folders"]
    ] == [
        "M0",
        "M6",
    ]
    assert not [p for p in everything_in(root) if p.split("/")[-1].startswith(".")]  # no leftovers


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("subject", ""),
        ("subject", "  "),
        ("subject", "../outside"),
        ("subject", "a/b"),
        ("subject", "a\\b"),
        ("subject", ".hidden"),
        ("subject", ".."),
        ("subject", "CON"),
        ("subject", "x:y"),
        ("subject", "ends with a dot."),
        ("subject", "tab\there"),
        ("subject", "x" * 65),
        ("session", "../M0"),
        ("session", "nul.txt"),
        ("name", "notes.txt"),
        ("name", ".c3d"),
        ("name", "../escape.c3d"),
        ("name", "sub/dir.c3d"),
    ],
)
def test_names_are_checked(
    client: TestClient, root: Path, c3d_bytes: bytes, field: str, value: str
) -> None:
    response = upload(client, c3d_bytes, **{field: value})
    assert response.status_code == 400, response.text
    assert everything_in(root) == []
    assert not (root.parent / "outside").exists() and not (root.parent / "escape.c3d").exists()


def test_clean_names_keep_ordinary_ones() -> None:
    assert clean_name(" S001 ", "subject") == "S001"
    assert clean_name("Patiënt 3 (M6)", "session") == "Patiënt 3 (M6)"
    with pytest.raises(UploadError):
        clean_name("LPT1.log", "file name")


@pytest.mark.parametrize(
    ("content", "status"),
    [
        (b"", 400),
        (b"hello, this is not a C3D file", 415),
        (b"\x02\x50" + bytes(600), 422),  # looks like one at first, but its parameters don't read
    ],
)
def test_files_that_are_not_c3d_are_refused_and_leave_nothing(
    client: TestClient, root: Path, content: bytes, status: int
) -> None:
    response = upload(client, content)
    assert response.status_code == status, response.text
    assert everything_in(root) == []  # no temporary file, no empty subject or session folder


def test_the_size_limit(root: Path, tmp_path: Path, c3d_bytes: bytes) -> None:
    client = connect(root, tmp_path, max_upload_bytes=len(c3d_bytes) - 1)
    response = upload(client, c3d_bytes)  # declared too large: refused before reading
    assert response.status_code == 413 and "limit" in response.json()["detail"]
    chunks = (c3d_bytes[i : i + 4096] for i in range(0, len(c3d_bytes), 4096))
    streamed = client.post(  # no Content-Length: stopped while reading
        "/api/uploads",
        params={"subject": "S01", "session": "M0", "name": "walk.c3d"},
        content=chunks,
    )
    assert streamed.status_code == 413
    assert everything_in(root) == []
    uploads = client.get("/api/info").json()["uploads"]
    assert uploads == {"enabled": True, "max_bytes": len(c3d_bytes) - 1}


def test_a_file_is_replaced_only_when_asked_and_never_while_open(
    client: TestClient, root: Path, c3d_bytes: bytes, make_c3d: Callable[..., Path]
) -> None:
    assert upload(client, c3d_bytes).status_code == 201
    again = upload(client, c3d_bytes)
    assert again.status_code == 409 and "already exists" in again.json()["detail"]
    other = make_c3d("source/other.c3d", n_frames=80).read_bytes()
    replaced = upload(client, other, overwrite=True)
    assert replaced.status_code == 201 and replaced.json()["replaced"] is True
    assert (root / "S01" / "M0" / "walk 01.c3d").read_bytes() == other
    opened = client.post("/api/trials", json={"path": "S01/M0/walk 01.c3d"})
    assert opened.status_code == 200, opened.text
    busy = upload(client, c3d_bytes, overwrite=True)
    assert busy.status_code == 409 and "open" in busy.json()["detail"]
    assert (root / "S01" / "M0" / "walk 01.c3d").read_bytes() == other


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need extra rights on Windows")
def test_a_linked_folder_cannot_lead_outside_the_data_folder(
    client: TestClient, root: Path, tmp_path: Path, c3d_bytes: bytes
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "S02").symlink_to(outside, target_is_directory=True)
    response = upload(client, c3d_bytes, subject="S02")
    assert response.status_code == 403
    assert list(outside.iterdir()) == []


def test_uploads_need_the_token(root: Path, tmp_path: Path, c3d_bytes: bytes) -> None:
    client = TestClient(
        create_app(Session(root), TOKEN, web_dir=None), base_url="http://127.0.0.1:8765"
    )
    assert upload(client, c3d_bytes).status_code == 401
    assert everything_in(root) == []


# ---------------------------------------------------------------- through a tunnel


def test_public_host_names() -> None:
    assert public_host("https://OML.example.org/") == "oml.example.org"
    assert public_host("oml.example.org:443") == "oml.example.org"
    assert public_host("http://oml.example.org/path?x=1") == "oml.example.org"


def test_a_tunnel_host_is_answered_only_when_configured(root: Path, tmp_path: Path) -> None:
    closed = TestClient(
        create_app(Session(root), TOKEN, web_dir=None), base_url="https://oml.example.org"
    )
    assert closed.post("/api/auth", json={"token": TOKEN}).status_code == 403
    app = create_app(Session(root), TOKEN, web_dir=None, public_hosts=["https://OML.example.org/"])
    tunnel = TestClient(app, base_url="https://oml.example.org")
    assert tunnel.get("/api/info").status_code == 401  # the host is fine, the token is still needed
    login = tunnel.post("/api/auth", json={"token": TOKEN})
    assert login.status_code == 204
    cookie = login.headers["set-cookie"]
    assert f"{COOKIE}=" in cookie and "HttpOnly" in cookie and "Secure" in cookie
    info = tunnel.get("/api/info")
    assert info.status_code == 200
    assert info.headers["Cache-Control"] == "no-store"
    assert (
        info.headers["Referrer-Policy"] == "no-referrer"
        and info.headers["X-Frame-Options"] == "DENY"
    )
    other = TestClient(app, base_url="https://evil.example.org")
    assert other.get("/api/info").status_code == 403


def test_the_cookie_is_secure_behind_an_https_proxy(root: Path) -> None:
    app = create_app(Session(root), TOKEN, web_dir=None, public_hosts=["oml.example.org"])
    proxied = TestClient(app, base_url="http://oml.example.org")  # cloudflared speaks plain HTTP
    login = proxied.post("/api/auth", json={"token": TOKEN}, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in login.headers["set-cookie"]
    local = TestClient(app, base_url="http://127.0.0.1:8765")
    assert "Secure" not in local.post("/api/auth", json={"token": TOKEN}).headers["set-cookie"]
