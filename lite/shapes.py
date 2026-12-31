"""A bounded opt-in session pool for CUDA OCR on memory-rich systems."""
import numpy as np
from time import perf_counter


class ShapePool:
    def __init__(self, first, factory, limit=28):
        self.first = first
        self.factory = factory
        self.limit = limit
        self.sessions = {}
        self.cold_seconds = 0.

    def run(self, name, x, step):
        key = (step, *x.shape[1:])
        cold = key not in self.sessions
        if cold:
            start = perf_counter()
            if len(self.sessions) >= self.limit:
                return self.first.run(None, {name:x})
            self.sessions[key] = self.factory() if self.sessions else self.first
        n = len(x)
        if n < step:
            padded = np.empty(key, dtype=x.dtype)
            padded[:n] = x
            padded[n:] = x[-1]
            x = padded
        result = [out[:n] for out in self.sessions[key].run(None, {name:x})]
        if cold:
            self.cold_seconds += perf_counter()-start
        return result
