from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pytest

from openmotionlabel.io import read_c3d
from openmotionlabel.io.mkr_mp import mkr_marker_names, read_mkr, read_mp
from openmotionlabel.io.processing_params import (
    anthropometrics,
    processing_parameters,
    subject_height,
)
from openmotionlabel.io.vsk import read_vsk

VSK = """<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<KinematicModel MODEL="PlugInGait" VERSION="2.3">
  <Parameters>
    <StaticParameter NAME="Bodymass" PRIOR="70" REQUIRED="1" VALUE="72.5"/>
    <StaticParameter NAME="Height" PRIOR="1700" REQUIRED="1" VALUE="1750"/>
    <StaticParameter NAME="LeftLegLength" PRIOR="900" VALUE="910"/>
    <Parameter NAME="ASISy" PRIOR="120" SD="0" VALUE="125.5"/>
    <Parameter NAME="LASIx" PRIOR="20" SD="0"/>
  </Parameters>
  <Skeleton>
    <Segment NAME="Pelvis" BOUNDS="0 0 0 0 0 0">
      <JointFree NAME="World_Pelvis"/>
      <Segment NAME="LeftFemur">
        <JointBall NAME="LeftHip"/>
        <Segment NAME="LeftTibia">
          <JointBall NAME="LeftKnee"/>
        </Segment>
      </Segment>
      <Segment NAME="RightFemur">
        <JointBall NAME="RightHip"/>
      </Segment>
    </Segment>
  </Skeleton>
  <MarkerSet>
    <Markers>
      <Marker NAME="LASI" POSITION="LASIx ASISy 75" SEGMENT="Pelvis" STATUS="required" RGB="255 0 0" RADIUS="12.5"/>
      <Marker NAME="RASI" POSITION="LASIx -ASISy 75" SEGMENT="Pelvis" STATUS="required"/>
      <Marker NAME="LKNE" POSITION="0 48.5 -386.8" SEGMENT="LeftFemur" STATUS="required"/>
      <Marker NAME="LTHI" POSITION="0 89.5 UNKNOWN" SEGMENT="LeftFemur" STATUS="optional"/>
      <Marker NAME="RKNE" POSITION="0 -48.5 -386.8" SEGMENT="RightFemur" STATUS="required"/>
    </Markers>
    <Sticks>
      <Stick MARKER1="LASI" MARKER2="RASI" RGB="0 0 255"/>
      <Stick MARKER1="LTHI" MARKER2="LKNE"/>
    </Sticks>
  </MarkerSet>
</KinematicModel>
"""


@pytest.fixture
def vsk_file(tmp_path: Path) -> Path:
    path = tmp_path / "subject.vsk"
    path.write_text(VSK, encoding="utf-8")
    return path


def test_read_vsk(vsk_file: Path) -> None:
    vsk = read_vsk(vsk_file)
    assert (vsk.model, vsk.version) == ("PlugInGait", "2.3")
    assert vsk.parameters["Bodymass"] == 72.5 and vsk.parameters["ASISy"] == 125.5
    assert vsk.parameters["LASIx"] == 20.0  # no VALUE: PRIOR is used, with a warning
    assert any("LASIx" in w and "PRIOR" in w for w in vsk.warnings)
    parents = {s.name: s.parent for s in vsk.segments}
    assert parents == {
        "Pelvis": None,
        "LeftFemur": "Pelvis",
        "LeftTibia": "LeftFemur",
        "RightFemur": "Pelvis",
    }
    assert {s.name: s.joint for s in vsk.segments}["LeftTibia"] == "JointBall"
    assert vsk.marker("RASI").position == (20.0, -125.5, 75.0)  # "-ASISy" is resolved
    assert vsk.marker("LASI").rgb == (255, 0, 0) and vsk.marker("LASI").radius == 12.5
    assert math.isnan(vsk.marker("LTHI").position[2])
    assert vsk.sticks == [("LASI", "RASI"), ("LTHI", "LKNE")]


def test_vsk_to_markerset(vsk_file: Path) -> None:
    ms = read_vsk(vsk_file).to_markerset()
    assert ms.marker("LKNE").mirror == "RKNE" and ms.marker("LTHI").optional
    assert {c.name: c.markers for c in ms.clusters} == {
        "Pelvis": ("LASI", "RASI"),
        "LeftFemur": ("LKNE", "LTHI"),
    }


def test_corrupted_vsk_is_read_in_tolerant_mode(vsk_file: Path, tmp_path: Path) -> None:
    # The same damage as found in real Nexus subject files: a truncated attribute.
    damaged = VSK.replace('PRIOR="70" REQUIRED="1" VALUE="72.5"/>', 'PRIOR="70" REQUIR56"/>')
    path = tmp_path / "damaged.vsk"
    path.write_text(damaged, encoding="utf-8")
    good, bad = read_vsk(vsk_file), read_vsk(path)
    assert any("tolerant" in w for w in bad.warnings)
    assert any("Bodymass" in w and "REQUIR56" in w for w in bad.warnings)
    assert bad.parameters["Bodymass"] == 70.0  # VALUE was lost; PRIOR is used
    assert bad.segments == good.segments
    assert bad.markers == good.markers and bad.sticks == good.sticks


def test_read_mkr_autolabel_layout(tmp_path: Path) -> None:
    path = tmp_path / "set.mkr"
    path.write_bytes(
        b"!MKR#2\r\n[Autolabel]\r\nLFHD\tLeft front head\r\n\r\nCLAV    Clavicle\r\n"
        b"# Displayed after the model has run\r\n[Outputs]\r\nPELO  Pelvis origin\r\n"
    )
    mkr = read_mkr(path)
    assert mkr.sections["Autolabel"] == [("LFHD", "Left front head"), ("CLAV", "Clavicle")]
    assert mkr_marker_names(path) == ["LFHD", "CLAV"] and mkr_marker_names(path, "Outputs") == [
        "PELO"
    ]
    assert mkr.sticks == []


def test_read_mkr_display_layout_with_sticks(tmp_path: Path) -> None:
    path = tmp_path / "display.mkr"
    path.write_bytes(
        b"!MKR#2\r\n[Display]\r\nLFHD\r\nRFHD\r\nLBHD\r\n\r\nLFHD,RFHD\r\nLFHD,LBHD\r\n"
    )
    mkr = read_mkr(path)
    assert mkr.marker_names() == ["LFHD", "RFHD", "LBHD"]
    assert mkr.sticks == [("LFHD", "RFHD"), ("LFHD", "LBHD")]


def test_read_mp(tmp_path: Path) -> None:
    path = tmp_path / "subject.mp"
    path.write_bytes(
        b"$Bodymass = 56 \r\n$Height = 1620 \r\n$LLegLength = 750 \r\n$Note = text\r\n"
    )
    assert read_mp(path) == {"Bodymass": 56.0, "Height": 1620.0, "LLegLength": 750.0}


def test_anthropometrics_unify_the_three_sources(
    vsk_file: Path, make_c3d: Callable[..., Path]
) -> None:
    from_vsk = anthropometrics(read_vsk(vsk_file).parameters)
    assert from_vsk["LeftLegLength"] == 910.0 and from_vsk["Height"] == 1750.0
    from_mp_style = anthropometrics({"LLegLength": 750.0, "RKneeWidth": 95.0, "Height": 1620.0})
    assert from_mp_style == {"Height": 1620.0, "LeftLegLength": 750.0, "RightKneeWidth": 95.0}
    trial = read_c3d(make_c3d(processing={"Height": 1690.0, "LLegLength": 880.0}))
    params = processing_parameters(trial)
    assert subject_height(params) == 1690.0 and anthropometrics(params)["LeftLegLength"] == 880.0
    assert subject_height({"Height": 0.0}) is None
