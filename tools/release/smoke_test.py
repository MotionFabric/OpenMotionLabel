"""Smoke test of an installed OpenMotionLabel, as a user would run it after ``pip install``.

    python tools/release/smoke_test.py [--work FOLDER]

Run it with the Python of a fresh environment where the built wheel is installed: it uses the
``oml`` command next to that Python. It checks that

1. ``oml --version`` answers;
2. ``oml example`` writes the example session;
3. ``oml label`` labels the static, then a walking trial with it, and ``oml fill`` and
   ``oml events`` finish it;
4. ``oml serve`` starts, the access token logs in, the interface and the API answer and list
   the example session, and the server stops;
5. the interface asks for its files with relative URLs, so it works under a proxy's prefix;
6. except on Windows, ``oml serve --uds`` answers on a Unix socket with the token as a Bearer
   header, and removes the socket when it stops.

It stops at the first failure with a message. Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import http.cookiejar
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def fail(message: str) -> None:
    print(f"FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def oml_command() -> str:
    scripts = os.path.dirname(sys.executable)
    found = shutil.which("oml", path=scripts) or shutil.which("oml")
    if found is None:
        fail(f"no `oml` command next to {sys.executable}: is OpenMotionLabel installed here?")
    return str(found)


def run(oml: str, *args: str) -> str:
    result = subprocess.run([oml, *args], capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        fail(
            f"oml {' '.join(args)} exited with {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result.stdout


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def serve_check(oml: str, root: Path) -> None:
    port = free_port()
    token = "smoke-test-token"
    server = subprocess.Popen(
        [oml, "serve", "--root", str(root), "--no-browser", "--port", str(port), "--token", token],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    try:
        for _ in range(120):  # up to 30 s to start
            if server.poll() is not None:
                fail(f"oml serve stopped:\n{server.stdout.read() if server.stdout else ''}")
            try:
                opener.open(f"{base}/api/info", timeout=2)
                fail("the API answered without the access token")
            except urllib.error.HTTPError as error:
                if error.code == 401:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.25)
        else:
            fail("oml serve did not answer within 30 s")
        login = urllib.request.Request(
            f"{base}/api/auth",
            data=json.dumps({"token": token}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener.open(login, timeout=10)
        info = json.load(opener.open(f"{base}/api/info", timeout=10))
        page = opener.open(f"{base}/", timeout=10).read().decode("utf-8", "replace")
        if '<div id="root">' not in page:
            fail("the interface is missing from the package (no index.html served)")
        assets = re.findall(r'(?:src|href)="([^"]*assets/[^"]+)"', page)
        if not assets or any(not a.startswith("./assets/") for a in assets):
            fail(f"the interface's files must have relative URLs (./assets/...), not {assets}")
        for asset in assets:  # resolved against the page, as a browser does
            opener.open(f"{base}/{asset[2:]}", timeout=10).read()
        listing = json.load(opener.open(f"{base}/api/files?dir=S01/M0", timeout=10))
        names = sorted(f["name"] for f in listing.get("files", []))
        if "walk01.c3d" not in names:
            fail(f"the example session is not listed: {names}")
        print(
            f"oml serve: version {info.get('version')}, interface and API answer, {len(names)} files listed"
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=10)
        self.socket_path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect(self.socket_path)


def uds_get(path: str, url: str, token: str | None = None) -> tuple[int, bytes]:
    connection = UnixConnection(path)
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        connection.request("GET", url, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def uds_check(oml: str, root: Path) -> None:
    """``oml serve --uds``, as a reverse proxy on the same computer reaches it."""
    folder = tempfile.mkdtemp(prefix="oml-", dir="/tmp" if os.path.isdir("/tmp") else None)
    path = os.path.join(folder, "oml.sock")  # short: a socket path has at most 103 bytes
    token = "smoke-test-socket-token"
    server = subprocess.Popen(
        [oml, "serve", "--root", str(root), "--uds", path],
        env={**os.environ, "OML_TOKEN": token},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(120):  # up to 30 s to start
            if server.poll() is not None:
                fail(f"oml serve --uds stopped:\n{server.stdout.read() if server.stdout else ''}")
            try:
                status, _ = uds_get(path, "/api/info")
                break
            except (ConnectionRefusedError, FileNotFoundError):
                time.sleep(0.25)
        else:
            fail("oml serve --uds did not answer within 30 s")
        if status != 401:
            fail(f"the API answered without the access token ({status})")
        if os.stat(path).st_mode & 0o077:
            fail(f"other users may connect to the socket ({oct(os.stat(path).st_mode)})")
        status, body = uds_get(path, "/api/files?dir=S01/M0", token)
        if status != 200 or "walk01.c3d" not in body.decode("utf-8", "replace"):
            fail(f"the example session is not listed over the socket ({status})")
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            output = server.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            server.kill()
            output = ""
    if os.path.exists(path):
        fail("oml serve --uds left its socket behind")
    if token in output:
        fail("oml serve --uds printed a token given in OML_TOKEN")
    shutil.rmtree(folder, ignore_errors=True)
    print("oml serve --uds: the API answers on the socket with a Bearer token")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--work", type=Path, help="folder for the example session (default: a temporary one)"
    )
    args = parser.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="oml-smoke-"))
    oml = oml_command()
    print(run(oml, "--version").strip())
    run(oml, "example", str(work), "--force")
    session = work / "S01" / "M0"
    static, walk = session / "S01 Cal 01.c3d", session / "walk01.c3d"
    report = json.loads(run(oml, "label", str(static), "--out", str(static), "--json"))
    if report.get("kind") != "static" or report.get("markers", 0) < 30:
        fail(f"the static was not labeled: {report}")
    labeled = session / "walk01-labeled.c3d"
    report = json.loads(run(oml, "label", str(walk), "--out", str(labeled), "--json"))
    if report.get("static") != static.name or report.get("unlabeled_samples", 1) != 0:
        fail(f"the walking trial was not labeled with the static: {report}")
    run(oml, "fill", str(labeled), "--out", str(labeled))
    run(oml, "events", str(labeled), "--out", str(labeled))
    print(f"oml example, label, fill, events: ok ({labeled.name})")
    serve_check(oml, work)
    if os.name != "nt":
        uds_check(oml, work)
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
