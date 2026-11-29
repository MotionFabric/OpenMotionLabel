# The whole pipeline on public recordings

These two scripts run OpenMotionLabel's whole pipeline (static, then walking trials, gap filling,
events, writing) on public recordings and score each step against what Vicon Nexus made of
them. The results are on the documentation's
[Validation](https://motionfabric.github.io/OpenMotionLabel/validation/) page.

1. **Fetch a few subjects** of the Van Criekinge et al. (2023) gait dataset (CC0, figshare). The
   C3D files come as one 463 MB zip; this reads its directory and then only the chosen subjects'
   entries, about 4 MB per subject:

    ```bash
    python fetch_van_criekinge.py /path/outside/the/repo --subjects 3
    ```

    `--list` lists the subjects and `--names SUBJ01 SUBJ07` picks some. Standard library only.

2. **Run and score the pipeline:**

    ```bash
    python run_pipeline.py /path/outside/the/repo/138_HealthyPiG_10.05 /path/to/work
    ```

    Each trial is unlabeled synthetically (`--level`, as `oml synth`), auto-labeled (the static
    first, then the walking trials with it), filled, given its events and written; each step is
    compared with the Nexus labels, positions and events. The work folder gets the files and a
    `report.json`. Needs OpenMotionLabel with its dev extras (`c3d`).

Both scripts refuse to write inside the repository: recordings never go into it.

Dataset: T. Van Criekinge, W. Saeys, S. Truijen, L. Vereeck, L. H. Sloot, A. Hallemans (2023).
A full-body motion capture gait dataset of 138 able-bodied adults across the life span and 50
stroke survivors. Scientific Data 10, 852. https://doi.org/10.1038/s41597-023-02767-y
