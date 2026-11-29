"""Stand-in (tests only)."""


class Vsk:
    def __init__(self, file):
        self.file = file


def getFromVskSubjectMp(vskInstance, resetFlag=False):
    return {"Bodymass": 70.0, "Height": 1750.0}, {"InterAsisDistance": 0.0}
