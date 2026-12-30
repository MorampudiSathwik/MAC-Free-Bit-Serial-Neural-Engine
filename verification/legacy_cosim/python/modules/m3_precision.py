"""M3: two-stage switch synchronizer and capture on inference command."""
class PrecisionController:
    def __init__(self):
        self.meta = self.sync = self.mode8 = 0

    def tick(self, sw0, capture=False, reset=False):
        if reset:
            self.meta = self.sync = self.mode8 = 0
        else:
            old_sync = self.sync
            self.sync, self.meta = self.meta, int(bool(sw0))
            if capture:
                self.mode8 = old_sync
        return 8 if self.mode8 else 4
