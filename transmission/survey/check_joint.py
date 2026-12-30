"""Check a conditional likelihood on synthetic data sharing a calibration mode."""
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag

from conditional import Conditional  # ExoDepot methods/conditional_spectra


def ratio(y, model, cov):
    """Direct log likelihood ratio of a fixed model to zero."""
    return model @ np.linalg.solve(cov, y - 0.5 * model)


def check():
    # Only use wavelengths. Keep 64 columns on either side of the detector gap.
    wave = np.load(Path(__file__).parent / "../wasp39b/data/wavelength.npy")
    gap = 1 + np.argmax(np.diff(wave))
    wave = wave[gap - 64 : gap + 64]
    x = np.arange(64)
    detector = 0.45 ** np.abs(x[:, None] - x)
    base = block_diag(detector, detector, np.eye(2))
    # Two auxiliary channels constrain a nuisance shared with the native spectrum.
    pattern = np.r_[np.sin(wave / 2), 1.0, -1.0]
    model = np.r_[np.cos(wave / 3), 0.3, 0.1]
    y = 0.8 * model + 0.5 * pattern
    for resolution in (100, 300, 600):
        labels = np.floor(resolution * np.log(wave / wave[0]))
        bins = (labels == np.unique(labels)[:, None]).astype(float)
        bins /= bins.sum(axis=1, keepdims=True)
        assert not np.any(bins[:, :64].any(axis=1) & bins[:, 64:].any(axis=1))
        a = block_diag(bins, np.eye(2))
        for shared in (False, True):
            cov = base + shared * np.outer(pattern, pattern)
            joint = Conditional(cov, a)
            coarse, detail = joint.log_ratio(y, model, np.zeros_like(y))
            direct = ratio(y, model, cov)
            assert_allclose(coarse, ratio(a @ y, a @ model, a @ cov @ a.T), atol=1e-10, rtol=0)
            assert_allclose(coarse + detail, direct, atol=1e-10, rtol=0)
            assert_allclose(joint.T @ cov @ a.T, 0, atol=1e-10)
            # A G395H-only contrast can double count the shared calibration.
            single = Conditional(cov[:-2, :-2], bins)
            _, single_detail = single.log_ratio(y[:-2], model[:-2], np.zeros(128))
            error = abs(coarse + single_detail - direct)
            if shared:
                assert error > 1e-5
            else:
                assert_allclose(error, 0, atol=1e-10)
            print(f"R={resolution} shared={shared} joint_error={abs(coarse + detail - direct):.3g} "
                  f"separate_error={error:.3g}")


if __name__ == "__main__":
    check()
