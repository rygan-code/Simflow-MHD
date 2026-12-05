"""Validate the actual Julia online writer fixture supplied by test_review_post.jl."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io_coeff import load_coefficients

velocity, times, grid, steps = load_coefficients(sys.argv[1], verbose=False)
assert velocity.shape == (1, 3, 4, 5, 3)
np.testing.assert_allclose(velocity[0, 0, ..., 0],
                           1 + grid["r_grid"][:, None] + grid["x_grid"][None, :])
np.testing.assert_allclose(velocity[0, 1, 1:, :, 0], 0.25, atol=1e-14)
np.testing.assert_allclose(times, [0.1])
print("PASS Julia writer -> Python normalized coefficients")
