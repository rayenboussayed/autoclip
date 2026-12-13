"""Selection memory budget - the candidate cap must bound a long transcript's footprint."""

from __future__ import annotations

from pathlib import Path

import pytest

from . import budgets
from .harness import peak_of, run_python

SELECTION_SNIPPET = """
import numpy as np
from autoclip.core import moments
from autoclip.core.config import parse, Config
from autoclip.core.styles import STYLES

cfg = parse(Config, {"clips": {"long": {"count": 1, "min_seconds": 180, "max_seconds": 600}}})
# 2 h of 2 s segments: far above the candidate cap.
segs = [(i * 2.0, i * 2.0 + 2.0, f"Sentence number {i} is here.", True) for i in range(3600)]
db = np.linspace(-40, -10, 14400, dtype=np.float32)
lex, kw = moments.build_lexicons(cfg)
cands = moments.text_candidates(segs, cfg.clips.long, 7200.0)
# Repeat so the RSS poller gets enough samples on a fast runner (each pass is the real work).
for _ in range(8):
    cands = moments.text_candidates(segs, cfg.clips.long, 7200.0)
    feats = moments.audio_features(cands, db) | moments.text_features(cands, segs, lex, kw)
    z = {f: moments.zscore(v) for f, v in feats.items()}
    for scene in STYLES:
        moments.scene_score(feats, scene, False, z)
print("candidates:", len(cands))
"""


@pytest.mark.memory
def test_selection_on_a_long_transcript_stays_within_budget(tmp_path: Path) -> None:
    """2 h of transcript through candidates, features and every scene's scoring must stay bounded."""
    code, samples = run_python(SELECTION_SNIPPET, [], out_dir=tmp_path / "case-selection")
    assert code == 0, f"the selection probe exited {code}"
    peak = peak_of(samples)
    assert len(samples) >= budgets.MIN_SAMPLES
    assert peak >= budgets.MIN_PEAK_MB * 1024 * 1024
    assert peak / (1024 * 1024) <= budgets.SELECTION_PEAK_MB, (
        f"tree peak {peak / (1024 * 1024):.1f} MB exceeded {budgets.SELECTION_PEAK_MB} MB"
    )
