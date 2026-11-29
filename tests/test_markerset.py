from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from openmotionlabel.markerset import MarkerSet, list_library, load_markerset

# Labels as they appear in pyCGM2 CGM2.4 full-body static and dynamic trials.
CGM24_STATIC = [
    "LFHD",
    "RFHD",
    "LBHD",
    "RBHD",
    "C7",
    "T10",
    "CLAV",
    "STRN",
    "RBAK",
    "LSHO",
    "LUPA",
    "LELB",
    "LFRM",
    "LWRA",
    "LWRB",
    "LFIN",
    "RSHO",
    "RUPA",
    "RELB",
    "RFRM",
    "RWRA",
    "RWRB",
    "RFIN",
    "LASI",
    "RASI",
    "LPSI",
    "RPSI",
    "LTHI",
    "LTHAP",
    "LTHAD",
    "LKNE",
    "LKNM",
    "LTIB",
    "LTIAP",
    "LTIAD",
    "LANK",
    "LMED",
    "LHEE",
    "LTOE",
    "LFMH",
    "LSMH",
    "LVMH",
    "RTHI",
    "RTHAP",
    "RTHAD",
    "RKNE",
    "RKNM",
    "RTIB",
    "RTIAP",
    "RTIAD",
    "RANK",
    "RMED",
    "RHEE",
    "RTOE",
    "RFMH",
    "RSMH",
    "RVMH",
]
CGM24_DYNAMIC = [
    m for m in CGM24_STATIC if m not in {"LKNM", "RKNM", "LMED", "RMED", "LSMH", "RSMH"}
]


def test_library_lists_complete_templates_only() -> None:
    names = list_library()
    assert {
        "pig_lower",
        "pig_full",
        "cgm1_kad_lower",
        "cgm11_lower",
        "cgm23_lower",
        "cgm24_lower",
        "cgm24_full",
    } <= set(names)
    assert not any(n.startswith("_") for n in names)


@pytest.mark.parametrize("name", list_library())
def test_every_library_template_is_valid(name: str) -> None:
    ms = load_markerset(name)
    assert not ms.abstract and ms.markers
    names = ms.marker_names
    assert len(names) == len(set(names))
    for m in ms.markers:
        if m.mirror:
            assert ms.marker(m.mirror).mirror == m.name and {m.side, ms.marker(m.mirror).side} == {
                "L",
                "R",
            }


def test_sides_and_mirrors_are_inferred_from_names() -> None:
    ms = load_markerset("pig_full")
    assert ms.marker("LASI").mirror == "RASI" and ms.marker("LASI").side == "L"
    assert ms.marker("C7").side == "C" and ms.marker("C7").mirror is None
    assert ms.marker("RBAK").mirror is None and ms.marker("RBAK").asym  # explicit `mirror: null`


def test_extends_builds_cgm24_on_cgm23_on_cgm11_on_pig() -> None:
    ms = load_markerset("cgm24_full")
    assert ms.name == "CGM2.4 full body"
    assert {"LTHAP", "LFMH", "LKNM", "LFHD", "RFIN"} <= set(ms.marker_names)
    assert ms.marker("LKNM").static_only and ms.marker("LSMH").static_only
    thigh = next(c for c in ms.clusters if c.name == "left_thigh")
    assert thigh.markers == ("LTHI", "LKNE", "LKNM", "LTHAP", "LTHAD")
    assert set(CGM24_STATIC) == set(ms.marker_names) - {"SACR", "LBAK"}
    assert "LKNM" not in ms.tracking_markers


def test_coverage_of_real_cgm24_trials() -> None:
    ms = load_markerset("cgm24_full")
    static = ms.coverage(CGM24_STATIC, static=True)
    assert static.complete and not static.extra and static.missing_optional == ["SACR", "LBAK"]
    dynamic = ms.coverage(CGM24_DYNAMIC)
    assert dynamic.complete
    assert sorted(dynamic.missing_static_only) == sorted(
        ["LKNM", "RKNM", "LMED", "RMED", "LSMH", "RSMH"]
    )
    assert ms.coverage(CGM24_DYNAMIC, static=True).missing_required  # a static trial needs them


def test_coverage_handles_alternatives_aliases_and_extras() -> None:
    ms = load_markerset("pig_full")
    labels = [m for m in ms.required_markers() if m not in {"LPSI", "RPSI"}] + [
        "SACR",
        "LFRA",
        "EXTRA1",
    ]
    cov = ms.coverage(labels)
    assert cov.complete  # SACR replaces LPSI and RPSI
    assert cov.aliases_used == {"LFRA": "LFRM"}
    assert cov.extra == ["EXTRA1"]
    without_pelvis_back = ms.coverage([m for m in labels if m != "SACR"])
    assert set(without_pelvis_back.missing_required) == {"LPSI", "RPSI"}


def test_user_template_can_extend_a_built_in(tmp_path: Path) -> None:
    path = tmp_path / "lab_set.yaml"
    path.write_text(
        "name: Lab set\n"
        "extends: pig_lower\n"
        "remove_markers: [SACR]\n"
        "markers:\n"
        "  - {name: LCAL, segment: LeftFoot, optional: true}\n"
        "  - {name: RCAL, segment: RightFoot, optional: true}\n"
        "extend_clusters: {left_foot: [LCAL], right_foot: [RCAL]}\n",
        encoding="utf-8",
    )
    ms = load_markerset(path)
    assert "SACR" not in ms.marker_names and ms.marker("LCAL").mirror == "RCAL"
    assert not ms.alternatives  # the SACR alternative went with it
    assert "LCAL" in next(c for c in ms.clusters if c.name == "left_foot").markers


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"markers": [{"name": "A"}, {"name": "A"}]}, "duplicate markers"),
        ({"markers": [{"name": "LX", "mirror": "RX"}]}, "mirror"),
        (
            {"markers": [{"name": "A", "segment": "Nowhere"}], "segments": [{"name": "Pelvis"}]},
            "unknown segment",
        ),
        ({"markers": [{"name": "A"}], "sticks": [["A", "B"]]}, "stick"),
        (
            {"markers": [{"name": "A"}], "clusters": [{"name": "c", "markers": ["A", "B"]}]},
            "cluster",
        ),
        (
            {
                "markers": [{"name": "A"}],
                "segments": [{"name": "S", "parent": "T"}, {"name": "T", "parent": "S"}],
            },
            "cycle",
        ),
    ],
)
def test_invalid_templates_are_rejected(change: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        MarkerSet.model_validate({"name": "bad", **change})


def test_unknown_template_name() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_markerset("no_such_set")
