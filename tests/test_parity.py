from pathlib import Path
import numpy as np
import pytest

from mie_surrogate._fortran import _meerhoff_mie
from mie_surrogate.inference import MeerhoffSurrogate
from mie_surrogate.physics import L_MAX


def test_fortran_matches_reference_run():
    miec, gsf, ncoef = _meerhoff_mie.run_mie_lognormal(
        0.41, 1.4179298, 0.0115125, 0.1402151, 2.5049725, 100, 100, 1e-13, 1e-13, 700
    )
    assert ncoef == 656
    assert np.isclose(miec[4], 0.90745810481075, rtol=1e-7)
    assert np.isclose(gsf[0, 1] / 3.0, 0.72154804666395, rtol=1e-7)


@pytest.mark.skipif(not Path("checkpoints/meerhoff_surrogate.pt").exists(), reason="Model not trained yet")
def test_surrogate_accuracy():
    surrogate = MeerhoffSurrogate("checkpoints/meerhoff_surrogate.pt")
    rng = np.random.default_rng(7)

    wavelength = rng.uniform(0.355, 1.065, size=20)
    reff = rng.uniform(0.15, 5.0, size=20)
    veff = rng.uniform(0.01, 0.6, size=20)
    nr = rng.uniform(1.05, 1.24, size=20)
    ni = 10.0 ** rng.uniform(-6, np.log10(0.3), size=20)

    preds = surrogate.predict(wavelength, reff, veff, nr, ni)

    for i in range(20):
        miec, _, _ = _meerhoff_mie.run_mie_lognormal(
            wavelength[i], nr[i], ni[i], reff[i], veff[i], 60, 64, 1e-13, 1e-13, L_MAX
        )
        assert np.isclose(preds["Qext"][i], miec[3], rtol=0.02)
        assert np.isclose(preds["a"][i], miec[4], rtol=0.01)
