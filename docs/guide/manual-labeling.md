# Labeling by hand

## Labeling a marker

Click a marker name in the marker list, then click its point in the 3D view. The next missing
marker is armed automatically: Tab skips one, Esc stops. To keep working on one marker, for
example to label all of its pieces, turn on **Lock label** above the list (or press L); the
armed label then stays active after each click.

## What a label covers

By default a label covers the piece of the trajectory between two gaps. **Apply to** in the
toolbar (keys 1 to 6) changes that:

| Key | Apply to | Covers |
|---|---|---|
| 1 | Piece between gaps | The clicked piece (the default) |
| 2 | Whole trajectory | The whole `*N` trajectory, as Nexus does |
| 3 | From this frame on | The trajectory from the current frame to its end |
| 4 | Up to this frame | The trajectory from its start to the current frame |
| 5 | Marked range | The frames between `[` and `]` |
| 6 | This frame only | One sample |

## Fixing labels

Clicking a point when no label is armed selects it. Then:

- **Relabel:** click another label; the same "Apply to" range applies.
- **Unlabel** (U), **split** the trajectory at this frame (S), or **delete** its samples (Delete).
- **Swap** its label with another one from the current frame on, for two markers that traded
  places.
- **Take a label off everywhere:** hover over its row in the marker list and click ×.
- **Delete unlabeled** removes every leftover `*N` trajectory at once.

N and Shift+N jump to the next or previous unlabeled piece. Ctrl/⌘ Z undoes and
Shift+Ctrl/⌘ Z (or Ctrl+Y) redoes; every action is one undo step.

## Saving, the edit log and crash recovery

Ctrl/⌘ S saves, over the trial or as a copy. The first time you save over a trial, the original
is kept as `<name>.c3d.orig`.

Every edit is also written as it happens to `<name>.oml.jsonl` next to the trial. After a
crash, reopening the trial offers to restore the unsaved edits, and a trial you saved over
reopens with its undo history. The same log replays the edits without the interface:

```bash
oml apply "walk01.oml.jsonl" --out walk01-labeled.c3d
```

See [Files it reads and writes](../reference/files.md) for what each file holds.
