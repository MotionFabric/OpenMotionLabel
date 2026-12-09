# Stability

OpenMotionLabel follows [semantic versioning](https://semver.org/) from 1.0.0 on. Within a major
version (1.x), everything this page lists keeps working as documented:

- **Minor versions** (1.1, 1.2, …) add features. They may add commands, options, settings and
  fields of `--json` output, never take one away or change its meaning.
- **Patch versions** (1.0.1, …) fix bugs.
- **Major versions** (2.0) may change what this page lists. Each such change is announced in the
  [changelog](../changelog.md) at least one minor version ahead.
- **Pre-releases** (`rc`, `b`, `a` in the version) may still change anything.

Programs that build on OpenMotionLabel can therefore pin a range such as
`openmotionlabel>=1.0,<2`.

## What is covered

| Part | What stays |
|---|---|
| Command line | The commands, arguments and options in the [command-line reference](cli.md), except the developer tools below, and the environment variables `OML_TOKEN`, `OML_CONFIG` and `OML_TEMPLATE_DIR`. Fields of `--json` output keep their names and meaning; new ones may appear. |
| Serving and embedding | `oml serve` on 127.0.0.1 or on a Unix socket (`--uds`) only its user may connect to. The interface works at `/` and under any path prefix a proxy strips. The token is accepted from a `?token=` link (exchanged for a cookie) and in an `Authorization: Bearer` header. Requests must be addressed to localhost or to a `--public-host` name. Pages may be framed only by the `server.frame_ancestors` origins. |
| Links | A page address with `?open=` opens that trial, with the optional `markerset`, `frame` and `marker` described in [Links to a trial](../guide/interface.md#links-to-a-trial). |
| Settings | The keys in the [settings reference](settings.md) and what they do. |
| Files | How C3D files are written, the `.c3d.orig` backup, the `.oml.jsonl` edit log (with its own format version) and template files, as described in [Files it reads and writes](files.md). |
| Python | `openmotionlabel.io`: `read_c3d`, `write_c3d`, `Trial`, `Event`, `ChannelKind`, `diff_trials`, `strip_prefix`, `classify_labels`. `openmotionlabel.io.c3d_header`: `read_c3d_info`, `C3DInfo`. `openmotionlabel.forceplates`: `compute_force_plates`. `openmotionlabel.markerset`: `load_markerset`, `list_library`, and `best_markerset` (in `openmotionlabel.markerset.match`). `openmotionlabel.filters`: `butterworth`, `FilterRecipe`. |

## What may change in any version

- **The HTTP API under `/api/`.** It serves OpenMotionLabel's own interface and changes with
  it. A reverse proxy passes it through; other programs should use the command line.
- **The interface:** its layout, panels and keyboard shortcuts.
- **Other Python modules and names** than the ones above. A Python API reference is planned;
  until then, code that imports anything else from `openmotionlabel` may need changes after an
  upgrade.
- **The developer tools:** `oml eval-static`, `eval-dynamic`, `eval-fill`, `eval-events` and
  `coverage`, and their reports.
