# Auto-labeling walking trials

Label the session's static first (auto-label it, check it, save it). Then open a walking trial
and press **Auto-label**. It takes about a second per 1,000 frames and is one undo step.

## The subject's static

The labels follow the subject's static: it gives the marker placement of this subject in this
session.

- **Where it is looked for:** in the trial's own folder first. Only when no file there is named
  like a static (`… Cal 01.c3d`, `static.c3d`, `calibration…`) are the sibling folders searched
  too, as in a Vicon Nexus session where the static sits in `Calibration` next to `gait`. In
  `<subject>/<session>/` folders, a session never borrows another session's static while it has
  one of its own.
- **Which one:** a static in the trial's own folder wins; among those, the most completely
  labeled one. A static you labeled here but did not save yet counts too. The panel names the
  static it used.
- **Without a static:** the trial is still labeled, but less well (it learns the subject from
  the trial itself), and the panel says so.

## What stays unlabeled

A sample that no label fits for sure stays unlabeled rather than getting a doubtful label. N jumps
to the next unlabeled piece. Ghost markers get a class (duplicate, background, extra marker on
the body, noise), and **Delete unlabeled** removes them.

## Reviewing

As for statics, uncertain labels get a "?" and the panel lists them. Two wrist-bar markers whose
distances to the elbow marker are about equal can come out swapped; the panel warns about those.
Labels you set by hand stay and guide the rest; labels from the file stay too, unless you choose
**Relabel all**.

## From the command line

The static is looked for the same way, or named with `--static`:

```bash
oml label walk01.c3d --out walk01-labeled.c3d
```

```bash
oml label walk01.c3d --static "../Calibration/S01 Cal 01.c3d" --out walk01-labeled.c3d
```

`oml eval-dynamic /path/to/labeled/sessions` measures it on your own labeled walking trials:
their labels are removed (synthetically, with gaps, ghosts and swapped trajectories), then
auto-labeled with the session's static and compared.
