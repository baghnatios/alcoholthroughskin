from pathlib import Path

import numpy as np
import pytest

from resolution.phase_study.external_skyn import PANELS, extract


@pytest.mark.parametrize("panel", PANELS)
def test_published_panel_has_a_bracketed_baseline_and_repeated_zero_tail(panel):
    folder = Path(__file__).resolve().parents[1] / "data/external/skyn_validation"
    if not (folder / f"session-{panel}.jpg").exists():
        pytest.skip("Original manufacturer chart is not cached")
    visit = extract(folder, panel, 0.5)
    assert np.array_equal(visit["breath_time"][:2], [-900, 0])
    assert np.all(visit["breath"][:2] == 0)
    assert np.all(visit["breath"][-10:] == 0)
    assert np.isfinite(visit["y"][visit["time"] <= 0]).sum() >= 10
    assert np.nanmax(visit["y"]) > 120
