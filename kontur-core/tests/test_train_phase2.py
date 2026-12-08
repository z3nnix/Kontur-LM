import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, "kontur-core/src")

import train_phase2 as tp
from checkpoint import save_checkpoint

class TestSessionBudget(unittest.TestCase):
	def test_duration_seconds(self):
		self.assertEqual(tp._duration_seconds("30s"), 30.0)
		self.assertEqual(tp._duration_seconds("20m"), 1200.0)
		self.assertEqual(tp._duration_seconds("1h"), 3600.0)
		self.assertEqual(tp._duration_seconds("1d"), 86400.0)
		self.assertEqual(tp._duration_seconds("45"), 45.0)
		with self.assertRaises(ValueError):
			tp._duration_seconds("soon")

	def test_parse_stop_at(self):
		self.assertIsNone(tp._parse_stop_at(None))
		self.assertIsNone(tp._parse_stop_at(""))
		self.assertIsNone(tp._parse_stop_at("never"))
		self.assertEqual(tp._parse_stop_at("1234.5"), 1234.5)
		self.assertEqual(tp._parse_stop_at("+20m", now=1000.0), 2200.0)
		self.assertEqual(tp._parse_stop_at("+1h", now=1000.0), 4600.0)
		dt = tp._parse_stop_at("2026-12-08T12:00:00")
		self.assertIsInstance(dt, float)

	def test_session_deadline_picks_earliest(self):
		class A: pass
		a = A()
		a.max_hours = 1.0
		a.stop_at = "+30m"
		d = tp._session_deadline(a, 1000.0)
		self.assertEqual(d, 2800.0)
		a.stop_at = "+2h"
		d = tp._session_deadline(a, 1000.0)
		self.assertEqual(d, 4600.0)
		a.stop_at = None
		a.max_hours = None
		self.assertIsNone(tp._session_deadline(a, 1000.0))

	def test_time_budget_margin(self):
		self.assertFalse(tp._time_budget_reached(None))
		self.assertFalse(tp._time_budget_reached(1000.0, 120.0, now=800.0))
		self.assertTrue(tp._time_budget_reached(1000.0, 120.0, now=880.0))
		self.assertTrue(tp._time_budget_reached(1000.0, 120.0, now=900.0))

class TestCheckpointWrite(unittest.TestCase):
	def test_atomic_checkpoint_with_version_and_fsync(self):
		with tempfile.TemporaryDirectory() as tmp:
			model = torch.nn.Linear(4, 4)
			path = os.path.join(tmp, "ckpt_00000001.pt")
			save_checkpoint(path, model, optimizer=None, step=1, tokens=123, tok_version="v", config={}, mup="muP-width-v2")
			self.assertGreater(os.path.getsize(path), 0)
			self.assertFalse(os.path.exists(path + ".tmp"))
			state = torch.load(path, map_location="cpu", weights_only=False)
			self.assertEqual(state["checkpoint_version"], 1)
			self.assertEqual(state["step"], 1)
			self.assertEqual(state["tokens"], 123)

if __name__ == "__main__":
	unittest.main()
