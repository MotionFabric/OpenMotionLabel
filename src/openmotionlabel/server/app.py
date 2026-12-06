"""The local web server behind the browser UI (``oml serve``).

Security model (the data are patient recordings):

* the server listens on 127.0.0.1 only, or on a Unix socket that only its own user may
  connect to (``oml serve --uds``, for a reverse proxy on the same computer);
* every request must carry a localhost ``Host`` header, which defeats DNS-rebinding attacks.
  For remote access through a tunnel that forwards to this port (Cloudflare Tunnel, for
  instance), the tunnel's host names are allowed explicitly (``oml serve --public-host``);
* ``/api`` requires a per-launch random token. The browser opens ``/?token=...``; the UI
  exchanges it (``POST /api/auth``) for an HttpOnly, SameSite=Strict cookie, so other web
  pages cannot use the API on the user's behalf. Over HTTPS the cookie is also Secure. A
  reverse proxy can send the token in an ``Authorization: Bearer`` header instead, so the
  browser never sees it;
* responses send no referrer (the launch URL holds the token), API responses are not cached,
  and pages may not be framed, except by the origins in the ``server.frame_ancestors``
  setting;
* file access is confined to the folder given to ``oml serve``; uploads add C3D files to it
  (``server/uploads.py``) unless the ``server.uploads`` setting turns them off.

The built UI asks for its assets and the API with relative URLs, so the same build works at
``/`` and under any path prefix that a reverse proxy strips.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.base import RequestResponseEndpoint
from starlette.types import Scope

from openmotionlabel import __version__
from openmotionlabel.bridges.pycgm2.client import (
    BridgeError,
    BridgeTimeout,
    BridgeUnavailable,
    WorkerFailed,
)
from openmotionlabel.core.commands import CommandRejected
from openmotionlabel.filters import FilterRecipe
from openmotionlabel.markerset.schema import list_library, load_markerset
from openmotionlabel.server.session import OpenTrial, PendingEdits, Session, events_json
from openmotionlabel.server.uploads import (
    DEFAULT_MAX_BYTES,
    UploadError,
    plan_upload,
    store_upload,
)

__all__ = ["COOKIE", "create_app", "frame_ancestor", "public_host"]

COOKIE = "oml_session"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PYCGM2_OFF = "pyCGM2 is turned off on this server (the pycgm2.enabled setting)"
_ORIGIN = re.compile(
    r"(https?)://((?:\*\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*|\[[0-9a-f:.]+\])(:[0-9]{1,5})?/?",
    re.IGNORECASE,
)


class AuthRequest(BaseModel):
    token: str


class OpenRequest(BaseModel):
    path: str
    markerset: str | None = None


class MarkerSetRequest(BaseModel):
    name: str


class CommandRequest(BaseModel):
    command: dict[str, Any]


class AutoLabelRequest(BaseModel):
    mode: Literal["keep", "relabel"] = "keep"
    """``keep`` leaves labels from the file in place; ``relabel`` replaces them."""
    avoid_heading: float | None = None
    """Degrees; look for a solution facing another way (after a wrong orientation)."""
    static: str | None = None
    """Moving trials: the subject's labeled static (a path in the data folder); by default one
    is looked for next to the trial."""


class SaveRequest(BaseModel):
    path: str | None = None
    """Relative to the data folder; omit to overwrite the trial's own file."""
    overwrite: bool = False
    prefixes: Literal["auto", "none", "subject"] = "auto"
    unlabeled: Literal["keep", "drop"] = "keep"
    model_outputs: Literal["keep", "drop"] = "keep"
    filter: bool = True
    """Filter the markers as the trial's filter recipe says."""


class DetectEventsRequest(BaseModel):
    threshold: float = 20.0
    """Normal force (N) above which a foot is on a plate."""
    min_contact: float = 0.1
    """Shortest contact (s)."""


class CGMCheckRequest(BaseModel):
    model: Literal["CGM1.0", "CGM1.1", "CGM2.1", "CGM2.2", "CGM2.3", "CGM2.4", "CGM2.5"] = "CGM1.1"
    static: str | None = None
    """Moving trials: the subject's labeled static (default: looked for next to the trial)."""


class CGMFillRequest(BaseModel):
    method: Literal["kalman", "pca"] = "kalman"


class CGMEventsRequest(BaseModel):
    method: Literal["oconnor", "intellevent", "zeni"] = "oconnor"


class FillPreviewRequest(BaseModel):
    label: str
    f0: int
    f1: int
    """The gap: frames ``[f0, f1)`` (indices from 0)."""
    method: str = "auto"
    donors: list[str] | None = None


class FillRequest(BaseModel):
    """One gap (``label``, ``f0``, ``f1``), or every open gap of ``labels`` (all labels)."""

    label: str | None = None
    f0: int | None = None
    f1: int | None = None
    method: str = "auto"
    donors: list[str] | None = None
    labels: list[str] | None = None
    max_length: int | None = 50
    max_error: float | None = 5.0
    edges: bool = False
    """Also extrapolate gaps at the start and end of the trial."""


class UiFiles(StaticFiles):
    """The built UI. Pages are revalidated on every load, so a browser never keeps an old
    index.html that points at assets a newer version no longer has; the hashed assets
    themselves never change and may be cached for good."""

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        if str(full_path).endswith(".html"):
            response.headers["Cache-Control"] = "no-cache"
        elif Path(full_path).parent.name == "assets":
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def _host_name(host_header: str) -> str:
    if host_header.startswith("["):
        return host_header[1:].split("]", 1)[0]
    return host_header.rsplit(":", 1)[0] if host_header.count(":") == 1 else host_header


def _binary(array: np.ndarray, shape: tuple[int, ...]) -> Response:
    data = np.ascontiguousarray(array, dtype="<f4").tobytes()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"X-OML-Shape": ",".join(str(n) for n in shape), "Cache-Control": "no-store"},
    )


def _trial_meta(opened: OpenTrial) -> dict[str, Any]:
    trial, state = opened.trial, opened.state
    rate = trial.point_rate
    sample = state.points[:: max(1, state.n_frames // 400)]
    valid = sample[~np.isnan(sample[..., 0])]
    if len(valid):
        low, high = np.percentile(valid, 1, axis=0), np.percentile(valid, 99, axis=0)
    else:
        low, high = np.array([-1000.0, -1000.0, 0.0]), np.array([1000.0, 1000.0, 2000.0])
    plates = trial.parameters.get("FORCE_PLATFORM", {})
    used = int(np.asarray(plates.get("USED", [0])).ravel()[0]) if "USED" in plates else 0
    return {
        "id": opened.id,
        "name": opened.path.name,
        "path": opened.rel,
        "frames": state.n_frames,
        "first_frame": trial.first_frame,
        "point_rate": rate,
        "duration": trial.duration,
        "units": trial.point_units,
        "channels": [
            {
                "index": j,
                "source": int(c),
                "label": trial.labels[int(c)],
                "kind": int(trial.kinds[int(c)]),
            }
            for j, c in enumerate(state.channels.tolist())
        ],
        "labels": state.labels.names,
        "events": events_json(trial, state.events),
        "subjects": trial.subject_names,
        "marker_sets_declared": [
            str(v) for v in trial.parameters.get("SUBJECTS", {}).get("MARKER_SETS", [])
        ],
        "analog": {"channels": len(trial.analog_labels), "rate": trial.analog_rate},
        "force_plates": {"used": used},
        "markerset": opened.markerset_name,
        "bounds": {"min": low.tolist(), "max": high.tolist()},
        "can_undo": opened.history.can_undo,
        "project": {
            "log": opened.log_path.name,
            "pending": opened.pending.unsaved_edits if opened.pending else 0,
        },
    }


def public_host(value: str) -> str:
    """A host name as given to ``--public-host`` (``https://oml.example.org/`` works too),
    lower-case and without scheme, port or path."""
    host = value.strip().lower()
    for scheme in ("https://", "http://"):
        if host.startswith(scheme):
            host = host[len(scheme) :]
    host = host.split("/", 1)[0]
    return _host_name(host)


def frame_ancestor(value: str) -> str:
    """One entry of the ``server.frame_ancestors`` setting as a ``frame-ancestors`` source:
    ``'self'`` (also written ``self``), ``'none'``, or an origin such as
    ``https://portal.example.org`` (a port and a leading ``*.`` are allowed). Anything else is
    a ValueError, so a setting cannot slip another directive into the header."""
    source = value.strip()
    if source.lower() in ("self", "'self'"):
        return "'self'"
    if source.lower() in ("none", "'none'"):
        return "'none'"
    match = _ORIGIN.fullmatch(source)
    if not match:
        raise ValueError(
            f"{value!r} is not an origin: use 'self' or one like https://portal.example.org"
        )
    scheme, host, port = match.groups()
    return f"{scheme.lower()}://{host.lower()}{port or ''}"


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or forwarded == "https"


def _same(value: str, token: str) -> bool:
    """Constant-time comparison, of bytes: ``compare_digest`` refuses non-ASCII strings."""
    return secrets.compare_digest(
        value.encode("utf-8", "surrogateescape"), token.encode("utf-8", "surrogateescape")
    )


def create_app(
    session: Session,
    token: str,
    *,
    web_dir: Path | None = WEB_DIR,
    public_hosts: Iterable[str] = (),
    max_upload_bytes: int = DEFAULT_MAX_BYTES,
    uploads: bool = True,
    pycgm2: bool = True,
    frame_ancestors: Iterable[str] = (),
) -> FastAPI:
    """The FastAPI application for one ``oml serve`` run. ``public_hosts``: host names a
    tunnel forwards to this server, besides localhost. ``uploads`` and ``pycgm2`` turn those
    features off when False. ``frame_ancestors``: who may show the pages in a frame
    (``'self'`` or origins, see ``frame_ancestor``); nobody by default."""
    allowed_hosts = LOCAL_HOSTS | {public_host(h) for h in public_hosts if public_host(h)}
    ancestors = list(dict.fromkeys(frame_ancestor(a) for a in frame_ancestors))
    framing = (
        ("Content-Security-Policy", "frame-ancestors " + " ".join(ancestors))
        if ancestors
        else ("X-Frame-Options", "DENY")
    )
    app = FastAPI(
        title="OpenMotionLabel",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.session = session

    def authenticated(request: Request) -> bool:
        """The token as the session cookie, or as ``Authorization: Bearer`` from a proxy."""
        scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
        bearer = credentials.strip() if scheme.lower() == "bearer" else ""
        candidates = (request.cookies.get(COOKIE, ""), bearer)
        return any(_same(value, token) for value in candidates if value)

    @app.middleware("http")
    async def guard(request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if _host_name(request.headers.get("host", "")).lower() not in allowed_hosts:
            response: Response = JSONResponse(
                {"detail": "this server only answers on localhost and its public host names"},
                status_code=403,
            )
        elif path.startswith("/api/") and path != "/api/auth" and not authenticated(request):
            response = JSONResponse(
                {"detail": "not authenticated"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        else:
            response = await call_next(request)
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(*framing)
        if path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    api = APIRouter(prefix="/api")

    def opened(trial_id: str) -> OpenTrial:
        try:
            return session.get(trial_id)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error

    @api.post("/auth", status_code=204)
    def auth(body: AuthRequest, request: Request) -> Response:
        if not _same(body.token, token):
            raise HTTPException(403, "wrong token")
        response = Response(status_code=204)
        response.set_cookie(
            COOKIE, token, httponly=True, samesite="strict", path="/", secure=_is_https(request)
        )
        return response

    @api.get("/info")
    def info() -> dict[str, Any]:
        sets = [(name, load_markerset(name)) for name in list_library()]
        return {
            "version": __version__,
            "root": str(session.root),
            "root_name": session.root.name,
            "markersets": [
                {"name": name, "title": ms.name, "markers": len(ms.markers)} for name, ms in sets
            ],
            "uploads": {"enabled": uploads, "max_bytes": max_upload_bytes},
            "pycgm2": {"enabled": pycgm2},
        }

    @api.get("/files")
    def files(dir: str = "") -> dict[str, Any]:
        try:
            return session.list_folder(dir)
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error

    @api.post("/uploads", status_code=201)
    async def upload(
        request: Request,
        subject: str = "",
        session_name: str = Query("", alias="session"),
        name: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Store the request's body (one C3D file) as
        ``<subject>/<session>/<name>`` in the data folder."""
        if not uploads:
            raise HTTPException(403, "uploads are turned off on this server")
        length = request.headers.get("content-length", "")
        try:
            target = plan_upload(subject, session_name, name)
            return await store_upload(
                session.root,
                target,
                request.stream(),
                max_bytes=max_upload_bytes,
                overwrite=overwrite,
                declared_size=int(length) if length.isdigit() else None,
                is_open=session.is_open,
            )
        except UploadError as error:
            raise HTTPException(error.status, str(error)) from error

    @api.post("/trials")
    def open_trial(body: OpenRequest) -> dict[str, Any]:
        try:
            return _trial_meta(session.open(body.path, body.markerset))
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except (OSError, ValueError) as error:
            raise HTTPException(422, f"cannot read {body.path}: {error}") from error

    @api.get("/trials/{trial_id}")
    def trial_meta(trial_id: str) -> dict[str, Any]:
        return _trial_meta(opened(trial_id))

    @api.delete("/trials/{trial_id}", status_code=204)
    def close_trial(trial_id: str) -> Response:
        session.close(trial_id)
        return Response(status_code=204)

    @api.put("/trials/{trial_id}/markerset")
    def set_markerset(trial_id: str, body: MarkerSetRequest) -> dict[str, Any]:
        opened(trial_id)
        try:
            return _trial_meta(session.set_markerset(trial_id, body.name))
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @api.get("/trials/{trial_id}/points")
    def points(trial_id: str) -> Response:
        state = opened(trial_id).state
        return _binary(state.points, (state.n_frames, state.n_channels, 3))

    @api.get("/trials/{trial_id}/tracklets")
    def tracklets(trial_id: str) -> dict[str, Any]:
        return opened(trial_id).payload()["tracklets"]

    def edit(trial_id: str, action: Callable[[OpenTrial], dict[str, Any]]) -> dict[str, Any]:
        target = opened(trial_id)
        try:
            return action(target)
        except (CommandRejected, PendingEdits) as error:
            raise HTTPException(409, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        except (KeyError, ValueError, TypeError) as error:
            raise HTTPException(400, f"invalid command: {error}") from error

    @api.get("/trials/{trial_id}/state")
    def state(trial_id: str) -> dict[str, Any]:
        return opened(trial_id).payload()

    @api.post("/trials/{trial_id}/commands")
    def run_command(trial_id: str, body: CommandRequest) -> dict[str, Any]:
        return edit(trial_id, lambda t: t.execute(body.command))

    @api.post("/trials/{trial_id}/undo")
    def undo(trial_id: str) -> dict[str, Any]:
        return edit(trial_id, lambda t: t.undo())

    @api.post("/trials/{trial_id}/redo")
    def redo(trial_id: str) -> dict[str, Any]:
        return edit(trial_id, lambda t: t.redo())

    @api.post("/trials/{trial_id}/project/restore")
    def restore(trial_id: str) -> dict[str, Any]:
        return edit(trial_id, lambda t: t.restore())

    @api.post("/trials/{trial_id}/project/discard")
    def discard(trial_id: str) -> dict[str, Any]:
        return edit(trial_id, lambda t: t.discard())

    @api.post("/trials/{trial_id}/autolabel")
    def autolabel(trial_id: str, body: AutoLabelRequest) -> dict[str, Any]:
        try:
            static = session.resolve(body.static) if body.static else None
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        payload = edit(
            trial_id,
            lambda t: t.autolabel(mode=body.mode, avoid_heading=body.avoid_heading, static=static),
        )
        report = payload.get("report", {})
        used = report.pop("static_path", None)
        if used:
            with contextlib.suppress(ValueError, PermissionError):
                report["static_rel"] = session.relative(Path(used).resolve())
        return payload

    @api.post("/trials/{trial_id}/save")
    def save(trial_id: str, body: SaveRequest) -> dict[str, Any]:
        opened(trial_id)
        try:
            return session.save(
                trial_id,
                path=body.path,
                overwrite=body.overwrite,
                prefixes=body.prefixes,
                unlabeled=body.unlabeled,
                model_outputs=body.model_outputs,
                filtered=body.filter,
            )
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except (FileExistsError, RuntimeError) as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except OSError as error:
            raise HTTPException(500, f"could not write the file: {error}") from error

    @api.get("/pycgm2")
    def pycgm2_status(refresh: bool = False) -> dict[str, Any]:
        """Whether pyCGM2 can be used, and if not, why and how to set it up."""
        if not pycgm2:  # never look for it, let alone start it
            return {
                "available": False,
                "reason": PYCGM2_OFF + ".",
                "source": None,
                "command": None,
                "tried": [],
                "info": None,
                "tested": False,
                "setup": "Whoever runs oml serve can set pycgm2.enabled to true and restart it.",
            }
        return session.pycgm2_status(refresh=refresh)

    def with_cgm(
        trial_id: str, action: Callable[[OpenTrial, Any], dict[str, Any]]
    ) -> dict[str, Any]:
        if not pycgm2:
            raise HTTPException(403, PYCGM2_OFF)
        target = opened(trial_id)
        try:
            cgm = session.cgm()
            return action(target, cgm)
        except BridgeUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except BridgeTimeout as error:
            raise HTTPException(504, str(error)) from error
        except WorkerFailed as error:
            raise HTTPException(422, f"pyCGM2: {error}") from error
        except BridgeError as error:
            raise HTTPException(502, str(error)) from error
        except PendingEdits as error:
            raise HTTPException(409, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @api.post("/trials/{trial_id}/cgm/check")
    def cgm_check(trial_id: str, body: CGMCheckRequest) -> dict[str, Any]:
        try:
            static = session.resolve(body.static) if body.static else None
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        return with_cgm(trial_id, lambda t, cgm: t.cgm_check(cgm, model=body.model, static=static))

    @api.post("/trials/{trial_id}/cgm/fill")
    def cgm_fill(trial_id: str, body: CGMFillRequest) -> dict[str, Any]:
        return with_cgm(trial_id, lambda t, cgm: t.cgm_fill(cgm, body.method))

    @api.post("/trials/{trial_id}/cgm/events")
    def cgm_events(trial_id: str, body: CGMEventsRequest) -> dict[str, Any]:
        return with_cgm(trial_id, lambda t, cgm: t.cgm_events(cgm, body.method))

    @api.get("/trials/{trial_id}/subject")
    def subject(trial_id: str) -> dict[str, Any]:
        target = opened(trial_id)
        return {"values": target.state.subject, "sources": target.subject_sources(session.root)}

    @api.post("/trials/{trial_id}/events/detect")
    def detect(trial_id: str, body: DetectEventsRequest) -> dict[str, Any]:
        return edit(
            trial_id,
            lambda t: t.detect_events(threshold=body.threshold, min_contact=body.min_contact),
        )

    @api.get("/trials/{trial_id}/fills")
    def fills(trial_id: str) -> dict[str, Any]:
        return opened(trial_id).fills_payload()

    @api.post("/trials/{trial_id}/fill/preview")
    def fill_preview(trial_id: str, body: FillPreviewRequest) -> dict[str, Any]:
        return edit(
            trial_id,
            lambda t: t.preview_fill(
                body.label, body.f0, body.f1, method=body.method, donors=body.donors
            ),
        )

    @api.post("/trials/{trial_id}/fill")
    def fill(trial_id: str, body: FillRequest) -> dict[str, Any]:
        return edit(
            trial_id,
            lambda t: t.fill(
                label=body.label,
                f0=body.f0,
                f1=body.f1,
                method=body.method,
                donors=body.donors,
                labels=body.labels,
                max_length=body.max_length,
                max_error=body.max_error,
                edges=body.edges,
            ),
        )

    @api.get("/trials/{trial_id}/filtered")
    def filtered(
        trial_id: str,
        label: str,
        method: str | None = None,
        cutoff: float = 6.0,
        order: int = 2,
    ) -> Response:
        target = opened(trial_id)
        recipe = FilterRecipe(method, cutoff, order) if method else None  # type: ignore[arg-type]
        try:
            data = target.filtered(label, recipe)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return _binary(data, data.shape)

    @api.get("/trials/{trial_id}/forceplates")
    def force_plates(trial_id: str) -> dict[str, Any]:
        plates = opened(trial_id).plates()
        return {
            "threshold": plates.threshold,
            "warnings": plates.warnings,
            "fields": ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "COPx", "COPy", "COPz", "Tz"],
            "plates": [
                {
                    "index": p.index,
                    "type": p.type,
                    "corners": p.corners.tolist(),
                    "center": p.center.tolist(),
                    "normal": p.rotation[:, 2].tolist(),
                    "display_sign": p.display_sign,
                    "has_data": p.has_data,
                }
                for p in plates.plates
            ],
        }

    @api.get("/trials/{trial_id}/forceplates/data")
    def force_plate_data(trial_id: str) -> Response:
        trial_open = opened(trial_id)
        n = trial_open.state.n_frames
        samples = trial_open.plates().at_point_rate(n)
        return _binary(samples, samples.shape)

    @api.get("/markersets/{name}")
    def markerset(name: str) -> dict[str, Any]:
        if name not in list_library():
            raise HTTPException(404, f"no built-in marker set {name!r}")
        return load_markerset(name).model_dump(mode="json")

    app.include_router(api)

    if web_dir is not None and (web_dir / "index.html").exists():
        app.mount("/", UiFiles(directory=web_dir, html=True), name="ui")
    else:

        @app.get("/", response_class=HTMLResponse)
        def missing_ui() -> str:
            return (
                "<!doctype html><title>OpenMotionLabel</title>"
                "<h1>OpenMotionLabel</h1><p>The server is running, but the browser UI has not been built. "
                "Run <code>npm install</code> and <code>npm run build</code> in <code>frontend/</code>, "
                "or use <code>npm run dev</code> during development.</p>"
            )

    return app
