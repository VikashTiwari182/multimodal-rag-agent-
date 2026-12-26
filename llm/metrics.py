import time
import logging

from contextlib import contextmanager

logger = logging.getLogger(__name__)


class PipelineMetrics:

    def __init__(self):

        self.durations = {}
        self.counters = {}

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()

        try:
            yield

        finally:
            elapsed = time.perf_counter() - start
            self.durations[name] = elapsed
            logger.info("Metric | %s | %.2f seconds", name, elapsed)

    def increment(self, name, value=1):
        self.counters[name] = (self.counters.get(name, 0) + value)

    def get_duration(self, name):
        return self.durations.get(name, 0)

    def get_count(self, name):
        return self.counters.get(name, 0)

    def log_report(self):
        logger.info("========== PIPELINE METRICS ==========")
        for name, duration in self.durations.items():
            logger.info("%s: %.2f seconds", name, duration)

        for name, count in self.counters.items():
            logger.info("%s: %s", name, count)
            
        logger.info("======================================")