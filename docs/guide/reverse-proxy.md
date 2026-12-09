# Behind a reverse proxy

A reverse proxy (nginx, Caddy, or a web portal with its own login) can put OpenMotionLabel at a
path of its own site, such as `https://lab.example.org/label/`, and log people in itself. The
proxy and `oml serve` run on the same computer.

## What the proxy does

- **Strips its prefix:** `/label/api/info` reaches OpenMotionLabel as `/api/info`. The interface
  asks for everything with relative URLs, so it works under any prefix, as long as the page is
  opened with its trailing slash: redirect `/label` to `/label/`. A
  [link to a trial](interface.md#links-to-a-trial) keeps its query: `/label/?open=S01/M0/walk01.c3d`.
- **Sends `Host: localhost`:** `oml serve` only answers requests addressed to localhost (or to a
  name given with `--public-host`).
- **Logs people in, then adds the token:** it sends OpenMotionLabel's access token in an
  `Authorization: Bearer <token>` header, so the browser never sees it. No cookie is set then.
- **Waits:** auto-labeling a long trial or filling every gap is one request that can take
  minutes. Give the proxy a read timeout of several minutes.
- **Passes headers through:** graphs and 3D data come with their shape in an `X-OML-Shape`
  header.

!!! danger "The proxy's login is the lock"
    The proxy adds the token to every request it forwards, so anyone it lets through can read and
    change the trials in the data folder. Put the location behind the proxy's login, and never
    forward requests from people it hasn't identified.

## Start OpenMotionLabel on a Unix socket

```bash
OML_TOKEN=<long random string> oml serve --root /path/to/data --uds /run/oml/oml.sock
```

- **Nothing listens on a port:** the socket is a file, created so that only the user who runs
  `oml serve` may connect (permissions 0600). Run the proxy as that user, or use a port on
  127.0.0.1 instead (`--port`) if it runs as another one. `--uds` is not available on Windows.
- **The token stays out of logs:** give it in `OML_TOKEN`, not on the command line, where other
  users could see it in the process list. When the token comes from `OML_TOKEN` or `--token`,
  `oml serve --uds` doesn't print it; when it makes one up, it prints it once.
- **Make a token** with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- **Stopping:** Ctrl+C, or SIGTERM from a service manager such as systemd, removes the socket
  file. A socket file left behind by a crash is replaced at the next start; a running server's
  socket is never taken over.

Check that it answers:

```bash
curl --unix-socket /run/oml/oml.sock -H "Authorization: Bearer $OML_TOKEN" http://localhost/api/info
```

## Settings for an embedded OpenMotionLabel

Each `oml serve` can have its own settings file (`OML_CONFIG=/path/to/config.json`), changed
with `oml config set`:

| Setting | Use it when |
|---|---|
| `server.frame_ancestors` | The portal shows OpenMotionLabel in a frame. `self` allows the proxy's own origin; other origins are written like `https://portal.example.org`. By default no page may frame it. |
| `server.uploads` | The portal brings the files itself: `false` hides **Upload** and refuses uploads. |
| `pycgm2.enabled` | pyCGM2 should never run, for example in a sandbox without it: `false` hides the CGM tab and never starts pyCGM2. |

```bash
OML_CONFIG=/etc/oml/config.json oml config set server.frame_ancestors self
```

## Example: nginx

```nginx
location = /label {
    return 301 /label/;
}

location /label/ {
    # Log people in here first (auth_request, an OpenID Connect module, ...).
    proxy_pass http://unix:/run/oml/oml.sock:/;   # the final / strips /label/
    proxy_set_header Host localhost;
    proxy_set_header Authorization "Bearer <token>";
    proxy_hide_header Set-Cookie;
    proxy_read_timeout 15m;
    client_max_body_size 100m;   # uploads; leave it out with server.uploads false
}
```

## Example: Caddy

```caddy
lab.example.org {
    redir /label /label/
    handle_path /label/* {
        # Log people in here first (forward_auth, for example).
        reverse_proxy unix//run/oml/oml.sock {
            header_up Host localhost
            header_up Authorization "Bearer {env.OML_TOKEN}"
            header_down -Set-Cookie
        }
    }
}
```

`handle_path` strips the prefix, and Caddy sets no timeout on the answer by default.

## Without a proxy login

For colleagues elsewhere without a portal, a tunnel with the token link is simpler: see
[Uploads and remote access](uploads-and-remote.md).
