"""Probe BTK's Python API conventions (run in the reference env)."""

import sys

import btk
import numpy as np

path = sys.argv[1]
reader = btk.btkAcquisitionFileReader()
reader.SetFilename(path)
reader.Update()
acq = reader.GetOutput()


def show(name, value):
    if isinstance(value, np.ndarray):
        print(f"{name}: ndarray {value.dtype} {value.shape} flags.owndata={value.flags.owndata}")
    else:
        print(f"{name}: {type(value).__name__} {value!r}"[:300])


show("first", acq.GetFirstFrame())
show("last", acq.GetLastFrame())
show("frames", acq.GetPointFrameNumber())
show("analog frames", acq.GetAnalogFrameNumber())
show("pf", acq.GetPointFrequency())
show("af", acq.GetAnalogFrequency())
show("spf", acq.GetNumberAnalogSamplePerFrame())
show("point unit", acq.GetPointUnit())
show("duration", acq.GetDuration())
show("max interp gap", acq.GetMaxInterpolationGap())
for t in ("Marker", "Angle", "Force", "Moment", "Power", "Scalar", "Reaction"):
    show(f"btkPoint.{t}", getattr(btk.btkPoint, t))
for t in ("Unknown", "Manual", "Automatic", "FromForcePlatform"):
    show(f"btkEvent.{t}", getattr(btk.btkEvent, t))
p = acq.GetPoint(0)
v = p.GetValues()
show("GetValues", v)
v[0, 0] = 12345.0
show("after writing to the returned array", p.GetValues()[0, 0])
show("GetResiduals", p.GetResiduals())
show("GetResidual(0)", p.GetResidual(0))
show("point type", p.GetType())
show("point description", p.GetDescription())
show("point frame number", p.GetFrameNumber())
missing = None
for point in btk.Iterate(acq.GetPoints()):
    r = point.GetResiduals().ravel()
    if (r < 0).any():
        missing = point
        break
if missing is not None:
    r = missing.GetResiduals().ravel()
    i = int(np.argmax(r < 0))
    show(f"missing sample of {missing.GetLabel()} values", missing.GetValues()[i])
    show("its residual", r[i])
for k, analog in enumerate(btk.Iterate(acq.GetAnalogs())):
    if k > 1:
        break
    show(f"analog {analog.GetLabel()} values", analog.GetValues())
    show("  unit", analog.GetUnit())
    show("  scale", analog.GetScale())
    show("  offset", analog.GetOffset())
    show("  gain", analog.GetGain())
    show("  description", analog.GetDescription())
for k, event in enumerate(btk.Iterate(acq.GetEvents())):
    if k > 2:
        break
    show(
        f"event {k}",
        (
            event.GetLabel(),
            event.GetContext(),
            event.GetFrame(),
            event.GetTime(),
            event.GetId(),
            event.GetDetectionFlags(),
            event.GetSubject(),
            event.GetDescription(),
        ),
    )
md = acq.GetMetaData()
show("root label", md.GetLabel())
show("root children", [md.GetChild(i).GetLabel() for i in range(md.GetChildNumber())])
point = md.FindChild("POINT").value()
show("POINT children", [point.GetChild(i).GetLabel() for i in range(point.GetChildNumber())])
for name in ("USED", "RATE", "LABELS", "UNITS", "ANGLES", "SCALE", "DATA_START"):
    it = point.FindChild(name)
    if it != point.End():
        info = it.value().GetInfo()
        show(f"POINT:{name} format", info.GetFormatAsString())
        show(f"POINT:{name} dims", info.GetDimensions())
        show(f"POINT:{name} ToString", info.ToString()[:4])
        show(f"POINT:{name} ToDouble", info.ToDouble()[:4])
        show(f"POINT:{name} ToInt", info.ToInt()[:4])
it = md.FindChild("NOPE")
show("FindChild(missing) == End()", it == md.End())
# FindChild(missing).value() segfaults in BTK (end iterator)
show("HasChild POINT", md.HasChildren())
fp = btk.btkForcePlatformsExtractor()
fp.SetInput(acq)
fp.Update()
plates = fp.GetOutput()
show("plates", plates.GetItemNumber())
if plates.GetItemNumber():
    plate = plates.GetItem(0)
    show("plate type", plate.GetType())
    show("plate corners", plate.GetCorners())
    show("plate corner 0", plate.GetCorner(0))
    show("plate origin", plate.GetOrigin())
    show("plate channels", plate.GetChannelNumber())
    show("plate channel 0 values", plate.GetChannel(0).GetValues())
    grw = btk.btkGroundReactionWrenchFilter()
    grw.SetInput(plates)
    grw.Update()
    show("threshold state", grw.GetThresholdState())
    show("threshold value", grw.GetThresholdValue())
    show("transform to global", grw.GetTransformToGlobalFrame())
    w = grw.GetOutput().GetItem(0)
    show("wrench position", w.GetPosition().GetValues())
    show("wrench position label", w.GetPosition().GetLabel())
    show("wrench force label", w.GetForce().GetLabel())
pt = btk.btkPoint(10)
show("new btkPoint(10) label", pt.GetLabel())
show("new btkPoint(10) values", pt.GetValues())
show("new btkPoint(10) residuals", pt.GetResiduals())
show("new btkPoint(10) type", pt.GetType())
pt2 = btk.btkPoint("X", 5)
show("new btkPoint('X', 5) residuals", pt2.GetResiduals().ravel())
pt2.SetValues(np.ones((5, 3)))
show("after SetValues residuals", pt2.GetResiduals().ravel())
ev = btk.btkEvent("Foot Strike", 1.25, "Left", btk.btkEvent.Automatic, "", "test")
show("new event frame", ev.GetFrame())
show("new event id", ev.GetId())
ev.SetFrame(200)
show("after SetFrame time", ev.GetTime())
clone = acq.Clone()
clone.GetPoint(0).SetValues(np.zeros((acq.GetPointFrameNumber(), 3)))
show("clone is deep (original value)", acq.GetPoint(0).GetValues()[1, 0])
try:
    acq.GetPoint("NO_SUCH_POINT")
except Exception as error:
    show("GetPoint(missing) raises", error)
