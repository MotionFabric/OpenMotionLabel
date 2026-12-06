from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from openmotionlabel import __version__
from openmotionlabel.cli import _unix_socket, app
from openmotionlabel.eval import load_truth
from openmotionlabel.io import ChannelKind, read_c3d

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_info_text_and_json(c3d_file: Path) -> None:
    result = runner.invoke(app, ["info", str(c3d_file)])
    assert result.exit_code == 0, result.output
    assert "120 frames at 100 Hz" in result.output and "LASI" in result.output
    data = json.loads(runner.invoke(app, ["info", str(c3d_file), "--json"]).output)
    assert data["unlabeled_channels"] == 2 and data["model_outputs"] == 5
    assert data["force_plates"] == {"used": 1, "types": [2]} and data["height_mm"] == 1750.0
    assert data["events"]["Left Foot Strike"] == 1


def test_check_io(c3d_file: Path) -> None:
    result = runner.invoke(app, ["check-io", str(c3d_file)])
    assert result.exit_code == 0, result.output
    assert "1/1 files are lossless" in result.output


def test_synth_writes_c3d_and_truth(c3d_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "unlabeled.c3d"
    result = runner.invoke(
        app, ["synth", str(c3d_file), str(out), "--level", "2", "--seed", "3", "--set", "pig_lower"]
    )
    assert result.exit_code == 0, result.output
    trial = read_c3d(out)
    assert set(trial.kinds.tolist()) == {ChannelKind.UNLABELED}
    truth, names, config = load_truth(tmp_path / "unlabeled.gt.npz")
    assert truth.shape == (trial.n_frames, trial.n_channels) and config.level == 2
    assert names == ["LASI", "RASI", "LPSI", "RPSI", "LTHI", "LKNE", "LTIB", "LANK"]


def test_markersets_list_and_show() -> None:
    listing = runner.invoke(app, ["markersets"])
    assert listing.exit_code == 0 and "cgm24_full" in listing.output
    shown = runner.invoke(app, ["markersets", "cgm24_full"])
    assert "LKNM[s]" in shown.output and "LeftFoot" in shown.output


def test_coverage(c3d_file: Path) -> None:
    result = runner.invoke(app, ["coverage", str(c3d_file), "--set", "pig_lower"])
    assert result.exit_code == 0, result.output
    assert "8 matched" in result.output
    line = next(row for row in result.output.splitlines() if row.startswith("missing (required)"))
    assert set(line.split(":")[1].split()) == {
        "RTHI",
        "RKNE",
        "RTIB",
        "RANK",
        "LHEE",
        "RHEE",
        "LTOE",
        "RTOE",
    }


def test_label_a_static_trial(static_c3d: Path, tmp_path: Path) -> None:
    out = tmp_path / "labeled.c3d"
    result = runner.invoke(app, ["label", str(static_c3d), "--out", str(out), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["markers"] == report["expected"] == 35 and report["markerset"] == "pig_full"
    labeled = read_c3d(out)
    assert len(labeled.channels_of(ChannelKind.MARKER)) == 35


def test_learn_a_template_from_labeled_statics(tmp_path: Path) -> None:
    from conftest import write_static
    from openmotionlabel.labeling import StaticTemplate

    corpus = tmp_path / "corpus"
    for seed in range(8):
        write_static(
            corpus / f"S{seed:03d}" / "Calibration" / f"S{seed:03d} Cal 01.c3d",
            labeled=True,
            seed=seed,
        )
    target = tmp_path / "pig_full.json"
    result = runner.invoke(app, ["learn", str(corpus), "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert "from 8 statics" in result.output
    template = StaticTemplate.load(target)
    assert template.source == "learned" and len(template.markers) == 35


def test_label_a_walking_trial_with_the_subjects_static(tmp_path: Path) -> None:
    from conftest import write_session

    static_path, walk_path = write_session(tmp_path)
    out = tmp_path / "walk01_labeled.c3d"
    result = runner.invoke(app, ["label", str(walk_path), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "moving" in result.output and f"static {static_path.name}" in result.output
    assert len(read_c3d(out).channels_of(ChannelKind.MARKER)) >= 30
    alone = runner.invoke(
        app, ["label", str(walk_path), "--out", str(out), "--no-search", "--json"]
    )
    assert alone.exit_code == 0, alone.output
    report = json.loads(alone.output)
    assert report["kind"] == "dynamic" and report["static"] is None
    assert any("no labeled static" in w for w in report["warnings"])
    refused = runner.invoke(
        app, ["label", str(walk_path), "--out", str(out), "--static", str(walk_path)]
    )
    assert refused.exit_code == 1 and "not a labeled static" in refused.output


def test_eval_dynamic_on_a_small_made_up_corpus(tmp_path: Path) -> None:
    from conftest import write_session

    corpus = tmp_path / "corpus"
    for seed in range(2):
        write_session(corpus, seed=seed, labeled_walk=True, name=f"S{seed:02d}")
    csv_out = tmp_path / "rows.csv"
    result = runner.invoke(
        app, ["eval-dynamic", str(corpus), "--level", "1", "--csv", str(csv_out)]
    )
    assert result.exit_code == 0, result.output
    assert "level 1: 2 trials scored (0 skipped" in result.output
    assert "without arm markers: wrong 0.000%" in result.output
    assert len(csv_out.read_text().splitlines()) == 3


def test_example_session_through_the_whole_pipeline(tmp_path: Path) -> None:
    """``oml example`` writes an unlabeled session that labels, fills and gets its events."""
    folder = tmp_path / "example"
    result = runner.invoke(app, ["example", str(folder)])
    assert result.exit_code == 0, result.output
    session = folder / "S01" / "M0"
    static, walk = session / "S01 Cal 01.c3d", session / "walk01.c3d"
    assert sorted(p.name for p in session.iterdir()) == [
        "S01 Cal 01.c3d",
        "walk01.c3d",
        "walk02.c3d",
    ]
    trial = read_c3d(walk)
    assert all(label.startswith("*") for label in trial.labels)
    assert float(trial.parameters["PROCESSING"]["Bodymass"][0]) == 72.0
    again = runner.invoke(app, ["example", str(folder)])
    assert again.exit_code == 1 and "--force" in again.output

    labeled = runner.invoke(app, ["label", str(static), "--out", str(static), "--json"])
    assert labeled.exit_code == 0, labeled.output
    assert json.loads(labeled.output)["markers"] >= 35
    out = tmp_path / "walk01-labeled.c3d"
    moving = json.loads(
        runner.invoke(app, ["label", str(walk), "--out", str(out), "--json"]).output
    )
    assert moving["static"] == "S01 Cal 01.c3d" and moving["unlabeled_samples"] == 0
    filled = tmp_path / "walk01-filled.c3d"
    assert runner.invoke(app, ["fill", str(out), "--out", str(filled)]).exit_code == 0
    gaps = read_c3d(filled)
    markers = gaps.channels_of(ChannelKind.MARKER)
    assert gaps.points[:, markers].shape[1] >= 35
    final = tmp_path / "walk01-events.c3d"
    events = runner.invoke(app, ["events", str(filled), "--out", str(final)])
    assert events.exit_code == 0, events.output
    found = {(e.context, e.label) for e in read_c3d(final).events}
    assert {("Left", "Foot Strike"), ("Right", "Foot Strike")} <= found

    forced = runner.invoke(app, ["example", str(folder), "--force"])
    assert forced.exit_code == 0 and all(label.startswith("*") for label in read_c3d(static).labels)


# ---------------------------------------------------------------- oml serve --uds

unix_only = pytest.mark.skipif(
    os.name == "nt" or not hasattr(socket, "AF_UNIX"), reason="Unix sockets"
)


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A folder with a short path: a socket's path may not exceed 103 bytes, and macOS's
    temporary folders are long."""
    folder = Path(tempfile.mkdtemp(prefix="oml-", dir="/tmp" if os.path.isdir("/tmp") else None))
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


class UnixConnection(http.client.HTTPConnection):
    """HTTP over a Unix socket, as a reverse proxy on the same computer talks to the server."""

    def __init__(self, path: Path) -> None:
        super().__init__("localhost", timeout=10)
        self.socket_path = str(path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect(self.socket_path)


def get(path: Path, url: str, **headers: str) -> tuple[int, dict[str, str], bytes]:
    connection = UnixConnection(path)
    try:
        connection.request("GET", url, headers=headers)
        response = connection.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        connection.close()


def flat(output: str) -> str:
    """Typer's error box without its frame and line breaks."""
    return " ".join(output.replace("│", " ").split())


@unix_only
def test_serve_on_a_unix_socket(
    make_c3d: Callable[..., Path], tmp_path: Path, short_dir: Path
) -> None:
    make_c3d("data/walk.c3d")
    sock = short_dir / "oml.sock"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"server.uploads": False, "server.frame_ancestors": "self"}))
    env = {**os.environ, "OML_TOKEN": "socket-token", "OML_CONFIG": str(config)}
    command = [sys.executable, "-c", "from openmotionlabel.cli import app; app()", "serve"]
    server = subprocess.Popen(
        [*command, "--uds", str(sock), "--root", str(tmp_path / "data")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                status, _, _ = get(sock, "/api/info")
                break
            except (ConnectionRefusedError, FileNotFoundError):
                assert server.poll() is None, server.communicate()[0]
                assert time.monotonic() < deadline, "oml serve did not answer within 30 s"
                time.sleep(0.1)
        assert status == 401
        assert stat.S_IMODE(sock.lstat().st_mode) == 0o600  # only this user may connect
        status, headers, body = get(sock, "/api/info", Authorization="Bearer socket-token")
        assert status == 200 and json.loads(body)["uploads"]["enabled"] is False
        assert headers["content-security-policy"] == "frame-ancestors 'self'"
        status, _, body = get(sock, "/api/files", Authorization="Bearer socket-token")
        assert status == 200 and [f["name"] for f in json.loads(body)["files"]] == ["walk.c3d"]
    finally:
        server.send_signal(signal.SIGTERM)  # as a supervisor such as systemd stops it
        output = server.communicate(timeout=30)[0]
    assert server.returncode == 0, output  # a clean exit, after cleaning up:
    assert not sock.exists()
    assert f"Listening on the Unix socket {sock}" in output
    assert "Turned off in the settings: uploads" in output
    assert "socket-token" not in output  # a token given in OML_TOKEN is never printed


@unix_only
def test_the_socket_takes_only_its_own_place(short_dir: Path) -> None:
    path = short_dir / "oml.sock"
    path.write_text("not a socket")
    with pytest.raises(typer.BadParameter, match="not a socket"):
        _unix_socket(path)
    path.unlink()
    live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    live.bind(str(path))
    live.listen()
    try:
        with pytest.raises(typer.BadParameter, match="another server is listening"):
            _unix_socket(path)
    finally:
        live.close()
    assert path.exists()  # left behind by a server that stopped: replaced
    listener, inode = _unix_socket(path)
    listener.close()
    assert path.lstat().st_ino == inode and stat.S_IMODE(path.lstat().st_mode) == 0o600
    with pytest.raises(typer.BadParameter, match="too long"):
        _unix_socket(short_dir / ("x" * 100))
    with pytest.raises(typer.BadParameter, match="cannot create"):
        _unix_socket(short_dir / "missing" / "oml.sock")


@unix_only
def test_serve_refuses_a_port_with_a_socket_and_bad_settings(
    tmp_path: Path, short_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OML_CONFIG", str(config))
    serve = ["serve", "--root", str(tmp_path), "--uds", str(short_dir / "oml.sock")]
    result = runner.invoke(app, [*serve, "--port", "9000"])
    assert result.exit_code == 2 and "not both" in flat(result.output)
    for settings, message in [
        ({"server.uploads": "maybe"}, "must be true or false"),
        ({"pycgm2.enabled": 2}, "must be true or false"),
        ({"server.frame_ancestors": ["https://a.example.org; script-src *"]}, "is not an origin"),
    ]:
        config.write_text(json.dumps(settings))
        result = runner.invoke(app, serve)
        assert result.exit_code == 2 and message in flat(result.output), result.output
    assert not (short_dir / "oml.sock").exists()
