"""The BTK layer pyCGM2 gets from the worker (``bridges/pycgm2/btk_compat.py``): BTK's numbers on
a synthetic file (reference values computed with BTK itself, ``tests/data/btk_reference.json``,
which ``tools/btk_reference/reference_values.py`` regenerates), agreement with OpenMotionLabel's
own C3D reading and writing, and BTK's interface."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from btk_synthetic import GAP, write_synthetic_c3d
from openmotionlabel.bridges.pycgm2 import btk_compat as btk
from openmotionlabel.io import read_c3d

REFERENCE = json.loads((Path(__file__).parent / "data" / "btk_reference.json").read_text())
SAMPLES = [60, 130, 200, 260, 330]


def read(path: Path) -> btk.btkAcquisition:
    reader = btk.btkAcquisitionFileReader()
    reader.SetFilename(str(path))
    reader.Update()
    return reader.GetOutput()


def write(acq: btk.btkAcquisition, path: Path) -> None:
    writer = btk.btkAcquisitionFileWriter()
    writer.SetInput(acq)
    writer.SetFilename(str(path))
    writer.Update()


def close(found: object, expected: object) -> bool:
    if isinstance(expected, list):
        assert isinstance(found, (list, tuple))
        return len(found) == len(expected) and all(
            close(f, e) for f, e in zip(found, expected, strict=True)
        )
    if isinstance(expected, float):
        return abs(float(found) - expected) <= 1e-9 * max(1.0, abs(expected))  # type: ignore[arg-type]
    return found == expected


@pytest.fixture
def synthetic(tmp_path: Path) -> Path:
    return write_synthetic_c3d(tmp_path / "synthetic.c3d")


def test_btk_numbers_on_a_synthetic_file(synthetic: Path) -> None:
    acq = read(synthetic)
    frames = [acq.GetFirstFrame(), acq.GetLastFrame(), acq.GetPointFrameNumber()]
    frames += [acq.GetAnalogFrameNumber(), acq.GetNumberAnalogSamplePerFrame()]
    assert frames == REFERENCE["frames"]
    events = [
        [e.GetLabel(), e.GetContext(), e.GetFrame(), round(e.GetTime(), 9), e.GetId()]
        for e in btk.Iterate(acq.GetEvents())
    ]
    assert events == REFERENCE["events"]
    lhee = acq.GetPoint("LHEE")
    assert close(
        [lhee.GetValues()[11].tolist(), float(lhee.GetResiduals()[11, 0])], REFERENCE["lhee_gap"]
    )
    metadata = acq.GetMetaData()
    labels = metadata.FindChild("POINT").value().FindChild("LABELS").value().GetInfo()
    assert list(labels.ToString()) == REFERENCE["labels"]
    mass = metadata.FindChild("PROCESSING").value().FindChild("Bodymass").value().GetInfo()
    found = [
        mass.GetFormatAsString(),
        list(mass.GetDimensions()),
        mass.ToDouble()[0],
        mass.ToString()[0],
    ]
    assert close(found, REFERENCE["bodymass"])
    extractor = btk.btkForcePlatformsExtractor()
    extractor.SetInput(acq)
    for name in ("grw", "grw_local", "fpw"):
        wrench_filter = (
            btk.btkGroundReactionWrenchFilter()
            if name.startswith("grw")
            else btk.btkForcePlatformWrenchFilter()
        )
        if name == "grw_local":
            wrench_filter.SetTransformToGlobalFrame(False)
        wrench_filter.SetInput(extractor.GetOutput())
        wrenches = wrench_filter.GetOutput()
        wrenches.Update()  # as pyCGM2 does: the update reaches back to the extractor
        found = [
            [
                w.GetPosition().GetValues()[SAMPLES].tolist(),
                w.GetForce().GetValues()[SAMPLES].tolist(),
                w.GetMoment().GetValues()[SAMPLES].tolist(),
                w.GetPosition().GetResiduals().ravel()[SAMPLES].tolist(),
            ]
            for w in btk.Iterate(wrenches)
        ]
        assert close(found, REFERENCE[name]), name


def test_reads_what_openmotionlabel_reads(synthetic: Path) -> None:
    acq, trial = read(synthetic), read_c3d(synthetic)
    for c, label in enumerate(trial.labels):
        point = acq.GetPoint(label)
        missing = np.isnan(trial.points[:, c, 0])
        assert np.array_equal(point.GetResiduals().ravel() < 0, missing)
        assert np.allclose(point.GetValues()[~missing], trial.points[~missing, c], atol=1e-4)
        assert not point.GetValues()[missing].any()  # BTK gives the stored zeros
    for k, label in enumerate(trial.analog_labels):
        assert np.allclose(acq.GetAnalog(label).GetValues().ravel(), trial.analogs[k], atol=1e-6)
    times = sorted(round(e.GetTime(), 6) for e in btk.Iterate(acq.GetEvents()))
    assert times == sorted(round(e.time, 6) for e in trial.events)


def test_trc_files_as_btk_writes_them(synthetic: Path, tmp_path: Path) -> None:
    """pyCGM2 hands OpenSim its trials as TRC files (CGM2.2 to 2.5): BTK's own bytes, with
    the gap left blank."""
    write(read(synthetic), tmp_path / "synthetic.trc")
    text = (tmp_path / "synthetic.trc").read_text(encoding="latin-1")
    assert text == REFERENCE["trc"]
    gap_row = text.splitlines()[6 + GAP[0]]
    assert gap_row.startswith(f"{GAP[0] + 1}\t") and "\t\t\t" in gap_row


def test_writes_files_that_read_back_the_same(synthetic: Path, tmp_path: Path) -> None:
    acq = read(synthetic)
    asis = acq.GetPoint("LASI")
    residuals = asis.GetResiduals().ravel()
    residuals[5] = 1.17
    asis.SetResiduals(residuals)
    angle = btk.btkPoint("LHipAngles", acq.GetPointFrameNumber(), btk.btkPoint.Angle)
    angle.SetValues(np.tile([10.0, -3.0, 2.5], (acq.GetPointFrameNumber(), 1)))
    acq.AppendPoint(angle)
    out = tmp_path / "written.c3d"
    write(acq, out)
    again = read(out)
    assert [p.GetLabel() for p in btk.Iterate(again.GetPoints())] == [
        "LASI",
        "RASI",
        "LHEE",
        "LHipAngles",
    ]
    assert again.GetPoint("LHipAngles").GetType() == btk.btkPoint.Angle
    for label in ("LASI", "RASI", "LHEE", "LHipAngles"):
        assert np.allclose(
            again.GetPoint(label).GetValues(), acq.GetPoint(label).GetValues(), atol=1e-4
        )
    assert np.array_equal(
        again.GetPoint("LHEE").GetResiduals().ravel()[GAP[0] : GAP[1]], [-1.0] * 4
    )
    for k in range(acq.GetAnalogNumber()):
        assert np.allclose(again.GetAnalog(k).GetValues(), acq.GetAnalog(k).GetValues(), atol=1e-4)
    assert [(e.GetLabel(), e.GetFrame()) for e in btk.Iterate(again.GetEvents())] == [
        (e.GetLabel(), e.GetFrame()) for e in btk.Iterate(acq.GetEvents())
    ]
    # the residual word follows the C3D standard (residual in the low byte), the header scale
    # matches POINT:SCALE, and OpenMotionLabel reads the angle as a model output
    scale = abs(
        again.GetMetaData()
        .FindChild("POINT")
        .value()
        .FindChild("SCALE")
        .value()
        .GetInfo()
        .ToDouble(0)
    )
    data = out.read_bytes()
    assert struct.unpack_from("<f", data, 12)[0] == pytest.approx(-scale)
    start = struct.unpack_from("<H", data, 16)[0]
    per_frame = 4 * 4 + 12 * 10
    word = struct.unpack_from("<f", data, (start - 1) * 512 + 4 * (5 * per_frame + 3))[0]
    assert int(word) == int(1.17 / scale) and int(word) < 128
    assert again.GetPoint("LASI").GetResidual(5) == pytest.approx(int(1.17 / scale) * scale)
    assert "LHipAngles" in read_c3d(out).labels


def test_iterating_while_removing_points(synthetic: Path) -> None:
    """pyCGM2's btkTools.cleanAcq removes points inside btk.Iterate (with BTK: freed memory)."""
    acq = read(synthetic)
    for point in btk.Iterate(acq.GetPoints()):
        acq.RemovePoint(point.GetLabel())
    assert acq.GetPointNumber() == 0


def test_btk_interface_details(synthetic: Path) -> None:
    acq = read(synthetic)
    with pytest.raises(RuntimeError, match=r"Acquisition::GetPoint\(string\)"):
        acq.GetPoint("NOPE")
    acq.RemovePoint("NOPE")  # BTK warns, nothing else
    values = acq.GetPoint("LASI").GetValues()
    values[0, 0] = 1e6
    assert acq.GetPoint("LASI").GetValues()[0, 0] != 1e6  # a copy, as BTK's
    assert acq.GetPoint("LASI").GetResiduals().shape == (40, 1)
    short = btk.btkPoint("X", 3)
    acq.AppendPoint(short)
    assert short.GetFrameNumber() == acq.GetPointFrameNumber()  # resized, as BTK does
    clone = acq.Clone()
    clone.GetPoint("LASI").SetValues(np.zeros((40, 3)))
    assert acq.GetPoint("LASI").GetValues().any()
    assert btk.btkEvent("Foot Strike", 1.25, "Left").GetFrame() == -1
    assert btk.btkEvent("Foot Strike", 125, "Left").GetTime() == -1.0
    metadata = acq.GetMetaData()
    missing = metadata.FindChild("NOPE")
    assert missing == metadata.End()
    with pytest.raises(RuntimeError):
        missing.value()  # BTK crashes here


def test_metadata_values_as_btk_stores_them() -> None:
    used = btk.btkMetaData("USED", 0).GetInfo()
    assert (used.GetFormatAsString(), used.GetDimensions(), used.ToString()) == (
        "Integer",
        (),
        ("0",),
    )
    assert btk.btkMetaData("USED", 70000).GetInfo().ToInt() == (4464,)  # 16-bit, as in C3D
    rate = btk.btkMetaData("RATE", 0.1).GetInfo()
    assert rate.GetFormatAsString() == "Real" and rate.ToDouble()[0] == pytest.approx(0.1, abs=1e-8)
    assert rate.ToDouble()[0] != 0.1  # stored as a 32-bit float
    units = btk.btkMetaData("UNITS", btk.btkStringArray(["deg", "Nmm", ""])).GetInfo()
    assert units.GetDimensions() == (3, 3) and units.ToString() == ("deg", "Nmm", "   ")
    names = btk.btkMetaData("NAMES", btk.btkStringArray(["S01001"])).GetInfo()
    names.SetValue(0, "XY")
    assert names.ToString() == ("XY    ",)
    channels = btk.btkMetaDataInfo([6, 2], list(range(1, 13)))
    assert channels.GetFormatAsString() == "Integer" and channels.GetDimension(0) == 6
    group = btk.btkMetaData("ANALYSIS")
    assert group.AppendChild(btk.btkMetaData("VALUES", btk.btkDoubleArray([1.5, 2])))
    assert not group.AppendChild(btk.btkMetaData("VALUES", 3))  # labels are unique
    child = btk.btkMetaDataCreateChild(group, "VALUES", btk.btkDoubleArray([7.0]))
    assert child.GetInfo().ToDouble() == (7.0,) and group.GetChildNumber() == 1
    group.RemoveChild("VALUES")
    assert not group.HasChildren()
