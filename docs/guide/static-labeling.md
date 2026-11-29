# Auto-labeling statics

Open a static (calibration) trial and press **Auto-label**. It takes a fraction of a second and
is one undo step. OpenMotionLabel recognises a static by how little the markers move, not by
its name.

## Reviewing the result

- **Uncertain labels** get a "?" in the marker list, and a panel lists what to check and what
  it could not find.
- **Fixing:** label a wrong marker by hand and press Auto-label again. Your labels stay and
  guide the fit. The panel also offers **Mirror left/right** and **Facing the other way**, for
  a whole-body mix-up.
- **Labels already in the file** are kept as they are, unless you choose **Relabel all**.

!!! tip "Check the hands"
    Wrist-bar and finger markers (WRA, WRB, FIN) sit close together and their arrangement
    depends on how the subject holds the hands, so they are the markers most often mixed up
    (see [Validation](../validation.md)). A static that is right sets up every walking trial of
    the session, so it is worth the look.

## A template learned from your statics

Auto-labeling fits a template of where the markers sit on a body. Without anything else it uses
a default template built from body proportions, scaled to the subject's height (from the
file's PROCESSING group when it is there). It works best with a template learned from your own
labeled statics:

```bash
oml learn /path/to/labeled/trials --markerset pig_full
```

That writes `~/.openmotionlabel/templates/pig_full.json` (or into `$OML_TEMPLATE_DIR`), which is
used from then on. The file holds only averages and spreads of marker positions, never a
recording.

`oml eval-static /path/to/labeled/trials` measures how well either template does on your
statics: their labels are removed, then auto-labeled again and compared.

## From the command line

```bash
oml label "S01 Cal 01.c3d" --out "S01 Cal 01 labeled.c3d"
```
