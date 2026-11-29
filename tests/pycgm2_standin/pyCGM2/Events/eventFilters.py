"""Stand-in (tests only)."""


class EventFilter:
    def __init__(self, procedure, acq):
        self.procedure = procedure
        self.acq = acq
        self.state = None

    def detect(self):
        self.state = self.procedure.detect(self.acq)

    def getState(self):
        return self.state
