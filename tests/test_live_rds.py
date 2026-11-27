"""Queue/lifecycle tests with fake decoders, without radio or audio access."""
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from signal_discover.live_rds import RDSWorker


def metadata(name="RADIO", pi="1234", text="Received text"):
    return dict(pi=pi, station_name=name, radio_text=text, synced=True, groups=3, valid_blocks=12)


class RDSWorkerTests(unittest.TestCase):
    def setUp(self):
        self.decoders = []
        self.gates = []
        self.workers = []
        self.factory_patch = patch("signal_discover.live_rds._make_decoder", side_effect=self.make_decoder)
        self.factory = self.factory_patch.start()
        self.addCleanup(self.factory_patch.stop)
        self.addCleanup(self.cleanup_workers)

    def make_decoder(self, sample_rate):
        decoder = Mock()
        decoder.process.return_value = metadata()
        self.decoders.append(decoder)
        return decoder

    def worker(self, **kwargs):
        worker = RDSWorker(**kwargs)
        self.workers.append(worker)
        return worker

    def gate(self):
        gate = threading.Event()
        self.gates.append(gate)
        return gate

    def cleanup_workers(self):
        for gate in self.gates:
            gate.set()
        for worker in self.workers:
            worker.close()
            self.assertFalse(worker._thread.is_alive(), "RDS thread leaked after normal cleanup")

    def wait_until(self, predicate, timeout=2):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            time.sleep(.002)
        self.assertTrue(predicate(), "RDS worker did not reach expected state")

    def test_feed_detaches_samples_and_snapshot_contains_only_copied_metadata(self):
        gate, entered = self.gate(), threading.Event()
        samples_seen = []
        result = metadata()
        result["debug_buffer"] = np.arange(100)

        def process(samples):
            entered.set()
            gate.wait(2)
            samples_seen.append(samples.copy())
            return result

        decoder = Mock(process=Mock(side_effect=process))
        self.factory.side_effect = None
        self.factory.return_value = decoder
        worker = self.worker()
        source = np.linspace(-1, 1, 10000, dtype=np.float32)
        expected = source.copy()
        self.assertTrue(worker.feed(source))
        self.wait_until(entered.is_set)
        source[:] = 99
        gate.set()
        self.wait_until(lambda: worker.snapshot()["synced"])
        np.testing.assert_array_equal(samples_seen[0], expected)
        snapshot = worker.snapshot()
        self.assertNotIn("debug_buffer", snapshot)
        self.assertFalse(any(isinstance(value, np.ndarray) for value in snapshot.values()))
        snapshot["station_name"] = "external mutation"
        result["station_name"] = "decoder mutation"
        self.assertEqual(worker.snapshot()["station_name"], "RADIO")
        self.factory.assert_called_once_with(400000)

    def test_discontinuity_clears_pi_ps_rt_and_discards_inflight_old_generation(self):
        gate, entered, old_finished = self.gate(), threading.Event(), threading.Event()
        first = Mock()
        calls = [0]

        def old_process(samples):
            calls[0] += 1
            if calls[0] == 2:
                entered.set()
                gate.wait(2)
                old_finished.set()
            return metadata("OLD", "1111", "Old station text")

        first.process.side_effect = old_process
        second = Mock()
        second.process.return_value = dict(pi="2222", station_name=None, radio_text=None,
                                           synced=True, groups=1, valid_blocks=4)
        self.factory.side_effect = [first, second]
        worker = self.worker()
        worker.feed(np.zeros(1000))
        self.wait_until(lambda: worker.snapshot()["station_name"] == "OLD")
        worker.feed(np.zeros(1000))
        self.wait_until(entered.is_set)
        worker.feed(np.empty(0), discontinuity=True)
        cleared = worker.snapshot()
        self.assertIsNone(cleared["pi"])
        self.assertIsNone(cleared["station_name"])
        self.assertIsNone(cleared["radio_text"])
        gate.set()
        self.wait_until(old_finished.is_set)
        time.sleep(.01)
        self.assertIsNone(worker.snapshot()["station_name"])
        worker.feed(np.ones(1000))
        self.wait_until(lambda: worker.snapshot()["pi"] == "2222")
        self.assertIsNone(worker.snapshot()["station_name"])
        self.assertIsNone(worker.snapshot()["radio_text"])
        self.assertEqual(self.factory.call_count, 2)

    def test_slow_decoder_overflow_drops_backlog_nonblocking_and_restarts_generation(self):
        gate, entered = self.gate(), threading.Event()
        first, second = Mock(), Mock()

        def slow(samples):
            entered.set()
            gate.wait(2)
            return metadata("STALE")

        first.process.side_effect = slow
        second.process.return_value = metadata("CURRENT")
        self.factory.side_effect = [first, second]
        worker = self.worker(max_blocks=2)
        worker.feed(np.zeros(1000))
        self.wait_until(entered.is_set)
        before = time.monotonic()
        for index in range(8):
            worker.feed(np.full(1000, index))
            self.assertLessEqual(worker.snapshot()["queued_blocks"], 2)
        self.assertLess(time.monotonic() - before, .2)
        self.assertGreaterEqual(worker.snapshot()["dropped_blocks"], 6)
        self.assertIsNone(worker.snapshot()["station_name"])
        gate.set()
        self.wait_until(lambda: worker.snapshot()["station_name"] == "CURRENT")
        self.assertEqual(self.factory.call_count, 2)
        self.assertLessEqual(second.process.call_count, 2)

    def test_large_input_is_bounded_to_sample_budget(self):
        captured = []
        decoder = Mock()
        decoder.process.side_effect = lambda samples: (captured.append(samples.copy()) or metadata())
        self.factory.side_effect = None
        self.factory.return_value = decoder
        worker = self.worker(sample_rate=192000, max_blocks=2)
        source = np.arange(100000, dtype=np.float32)
        worker.feed(source)
        self.wait_until(lambda: worker.snapshot()["synced"])
        self.assertEqual(len(captured[0]), 9600)
        np.testing.assert_array_equal(captured[0], source[-9600:])
        self.assertEqual(worker.snapshot()["dropped_blocks"], 1)

    def test_decoder_error_clears_old_metadata_then_recovers_with_fresh_decoder(self):
        first, second = Mock(), Mock()
        first.process.side_effect = [metadata("OLD"), ValueError("RDS decoder failed")]
        second.process.return_value = metadata("NEW", "5678")
        self.factory.side_effect = [first, second]
        worker = self.worker()
        worker.feed(np.zeros(1000))
        self.wait_until(lambda: worker.snapshot()["station_name"] == "OLD")
        worker.feed(np.ones(1000))
        self.wait_until(lambda: worker.snapshot()["errors"] == 1)
        snapshot = worker.snapshot()
        self.assertIn("RDS decoder failed", snapshot["error"])
        self.assertIsNone(snapshot["station_name"])
        self.assertIsNone(snapshot["pi"])
        worker.feed(np.ones(1000))
        self.wait_until(lambda: worker.snapshot()["station_name"] == "NEW")
        self.assertEqual(worker.snapshot()["error"], "")
        self.assertEqual(worker.snapshot()["errors"], 1)

    def test_missing_decoder_and_bad_input_do_not_raise_into_audio(self):
        self.factory.side_effect = ImportError("RDS unavailable")
        worker = self.worker()
        worker.feed(np.zeros(1000))
        self.wait_until(lambda: worker.snapshot()["errors"] == 1)
        self.assertIn("RDS unavailable", worker.snapshot()["error"])
        self.assertFalse(worker.feed(np.array([np.nan])))
        self.assertEqual(worker.snapshot()["errors"], 2)
        self.assertIn("non finiti", worker.snapshot()["error"])

    def test_close_is_bounded_and_never_publishes_a_late_result(self):
        gate, entered = self.gate(), threading.Event()

        def slow(samples):
            entered.set()
            gate.wait(4)
            return metadata("TOO LATE")

        self.factory.side_effect = None
        self.factory.return_value = Mock(process=Mock(side_effect=slow))
        worker = self.worker()
        worker.feed(np.zeros(1000))
        self.wait_until(entered.is_set)
        before = time.monotonic()
        worker.close()
        self.assertLess(time.monotonic() - before, 1.2)
        self.assertFalse(worker.feed(np.ones(1000)))
        gate.set()
        self.wait_until(lambda: not worker._thread.is_alive())
        self.assertIsNone(worker.snapshot()["station_name"])
        self.assertEqual(worker.snapshot()["queued_blocks"], 0)

    def test_normal_close_joins_worker_and_accepts_repeated_close(self):
        worker = self.worker()
        worker.feed(np.zeros(1000))
        self.wait_until(lambda: worker.snapshot()["synced"])
        worker.close()
        worker.close()
        self.assertFalse(worker._thread.is_alive())
        self.assertTrue(worker._thread.daemon)
        self.assertFalse(worker.feed(np.zeros(1000)))


if __name__ == "__main__":
    unittest.main()
