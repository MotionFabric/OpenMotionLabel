# Privacy and security

OpenMotionLabel was written for gait labs that work with patient recordings. It keeps them on
your computer unless you decide otherwise.

## Where the data stay

- **Local processing:** everything runs on the computer where `oml serve` runs. There is no
  cloud service, no account and no telemetry.
- **Local server:** `oml serve` listens on 127.0.0.1 only, or on a Unix socket that only its
  own user may connect to (`--uds`), so other computers cannot reach it. It answers only
  requests addressed to localhost (and to the host names you allow with `--public-host`), which
  blocks DNS-rebinding attacks from web pages.
- **Access token:** the browser gets in with a random token from the link `oml serve` opens,
  exchanged for a session cookie (HttpOnly, SameSite=Strict, and Secure over HTTPS). Other
  programs and web pages on the same computer cannot use the server without it. A reverse proxy
  can send the token in an `Authorization: Bearer` header instead, so that the browser never
  holds it (see [Behind a reverse proxy](guide/reverse-proxy.md)).
- **No framing:** other web pages cannot show OpenMotionLabel in a frame, except the origins
  you allow with the `server.frame_ancestors` setting.
- **Confined to one folder:** the interface can only read and write inside the folder given to
  `--root`. Uploads cannot lead outside it either.
- **Learned templates** (`oml learn`) hold averages and spreads of marker positions, never a
  recording or a name.

## Remote access

Through a tunnel or a reverse proxy, colleagues can use OpenMotionLabel from elsewhere (see
[Uploads and remote access](guide/uploads-and-remote.md) and
[Behind a reverse proxy](guide/reverse-proxy.md)). Then recordings do leave the computer:

- Put an authentication service such as Cloudflare Access in front of the host name, or the
  proxy's own login; the token alone is a single secret in a link.
- Cloudflare decrypts the traffic at its edge. Check with your data protection officer (GDPR)
  first, and use pseudonymised subject codes and file names.

## What to keep out of bug reports

When you report a problem, describe it without recordings: no C3D files of patients, no subject
names or codes, no screenshots that show them. `oml example` makes a synthetic session to show a
problem on, and `oml synth` makes an unlabeled copy of a labeled trial for testing.

## Reporting a vulnerability

Please report security problems privately, through
[GitHub's security advisories](https://github.com/MotionFabric/OpenMotionLabel/security/advisories/new),
not in a public issue. See also the repository's `SECURITY.md`.

## Not a medical device

OpenMotionLabel is research software. It has not been certified as a medical device; check its
results before using them for clinical decisions.
