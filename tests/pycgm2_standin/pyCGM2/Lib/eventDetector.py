"""Stand-in (tests only): a left and a right foot strike and foot off at fixed frames."""

from openmotionlabel.io import Event


def _events(acq, offset):
    rate, first = acq.point_rate, acq.first_frame
    found = []
    for k, (label, context) in enumerate(
        [
            ("Foot Strike", "Left"),
            ("Foot Off", "Left"),
            ("Foot Strike", "Right"),
            ("Foot Off", "Right"),
        ]
    ):
        found.append(
            Event(
                label,
                context,
                (first - 1 + offset + 10 * k) / rate,
                "",
                "",
                1 if label == "Foot Strike" else 2,
            )
        )
    acq.events = found
    return acq, 0


def zeni(acqGait, footStrikeOffset=0, footOffOffset=0):
    return _events(acqGait, 5)


def oconnor(acqGait):
    return _events(acqGait, 6)


def intellEvent(acqGait):
    return _events(acqGait, 7)
