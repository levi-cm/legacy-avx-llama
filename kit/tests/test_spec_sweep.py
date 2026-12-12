"""Verify sweep aggregation and report schema using server counter fixtures."""

import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "lib"))
from report import spec_sweep_section
from spec_sweep import run_sweep, summarize


def metrics(drafted, accepted, steps):
    return "\n".join(f"llamacpp:spec_decode_num_{name}_total {value}" for name, value in (
        ("draft_tokens", drafted), ("accepted_tokens", accepted), ("drafts", steps)))


class SpecSweepTests(unittest.TestCase):
    def test_sweep_schema_and_report(self):
        baseline = summarize([dict(predicted_n=128, predicted_ms=1000)] * 3, metrics(0, 0, 0))
        # Offered lengths vary: depth alone cannot tell us the number of verify steps.
        spec = summarize([
            dict(predicted_n=128, predicted_ms=300, draft_n=80, draft_n_accepted=60),
            dict(predicted_n=128, predicted_ms=500, draft_n=40, draft_n_accepted=10),
            dict(predicted_n=128, predicted_ms=700),
        ], metrics(120, 70, 80))
        out = Path(sys.argv[1]) / "sweep-fixture"
        args = argparse.Namespace(out=out, command=["llama-server"], method="mtp",
                                  max_depth=3, p_min=0.5, draft=None, timeout=1)
        with patch("spec_sweep.measure", side_effect=[baseline] + [dict(spec) for _ in range(3)]):
            run_sweep(args)
        sweep = json.loads((out / "spec-sweep.json").read_text(encoding="utf-8"))
        self.assertEqual(sweep, dict(
            schema="kit-spec-sweep/1", method="mtp", slots=1, context_tokens=512,
            tokens_per_prompt=128, prompts=["code", "prose", "qa"],
            depths=[
                dict(depth=0, drafted_tokens=0, accepted_tokens=0, verify_steps=0,
                     generated_tokens=384, generation_ms=3000, acceptance_rate=None,
                     accepted_per_verify_step=None, tokens_per_second=128, speedup_vs_baseline=1),
                *[dict(depth=depth, drafted_tokens=120, accepted_tokens=70, verify_steps=80,
                       generated_tokens=384, generation_ms=1500, acceptance_rate=70/120,
                       accepted_per_verify_step=70/80, tokens_per_second=256, speedup_vs_baseline=2)
                  for depth in (1, 2, 3)],
            ]))
        lines = spec_sweep_section(out)
        self.assertIn("| 0 (no spec) | - | - | 128.00 | 1.000x |", lines)
        self.assertIn("| 3 | 58.33% | 0.875 | 256.00 | 2.000x |", lines)

    def test_incomplete_or_inconsistent_sample_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timings"):
            summarize([dict(predicted_n=127, predicted_ms=1000)], metrics(0, 0, 0))
        with self.assertRaisesRegex(ValueError, "draft counters"):
            summarize([dict(predicted_n=128, predicted_ms=1000)], metrics(1, 0, 1))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
