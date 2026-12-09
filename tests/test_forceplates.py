from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import ezc3d
import numpy as np
import pytest

from openmotionlabel.forceplates import compute_force_plates
from openmotionlabel.io import Trial, read_c3d


def test_type2_plate_matches_ezc3d(c3d_file: Path) -> None:
    trial = read_c3d(c3d_file)
    plates = compute_force_plates(trial)
    assert len(plates.plates) == 1 and not plates.warnings
    ours = plates.plates[0]
    reference = ezc3d.c3d(str(c3d_file), extract_forceplat_data=True)["data"]["platform"][0]
    np.testing.assert_allclose(ours.force, reference["force"].T, atol=1e-6)
    contact = np.abs(reference["force"][2]) >= plates.threshold
    assert contact.any()
    np.testing.assert_allclose(
        ours.cop[contact], reference["center_of_pressure"].T[contact], atol=1e-4
    )
    normal = ours.rotation[:, 2]
    np.testing.assert_allclose(
        ours.free_moment[contact], reference["Tz"].T[contact] @ normal, atol=1e-6
    )
    assert np.isnan(ours.cop[~contact]).all()
    np.testing.assert_allclose(ours.corners, reference["corners"].T)


CORNERS = np.array([[0, 0, 0], [500, 0, 0], [500, 400, 0], [0, 400, 0]], dtype=float).T
TURNED = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)


@pytest.mark.parametrize("origin_z", [40.5, -40.5])
@pytest.mark.parametrize(
    "corners",
    [CORNERS, TURNED @ CORNERS + [[800], [300], [0]], CORNERS[:, [3, 2, 1, 0]]],
    ids=["aligned", "turned", "z-down"],
)
def test_moment_and_cop_match_ezc3d_for_any_origin_and_layout(
    make_c3d: Callable[..., Path], tmp_path: Path, origin_z: float, corners: np.ndarray
) -> None:
    # Both reverse an ORIGIN with a negative z (the sensor lies below the surface), and both give
    # the moment about the surface centre, for plates turned in the lab or with z pointing down.
    c = ezc3d.c3d(str(make_c3d()))
    c["parameters"]["FORCE_PLATFORM"]["CORNERS"]["value"] = corners.reshape(3, 4, 1)
    c["parameters"]["FORCE_PLATFORM"]["ORIGIN"]["value"] = np.array([[1.0], [-2.0], [origin_z]])
    path = tmp_path / "plate.c3d"
    c.write(str(path))
    plate = compute_force_plates(read_c3d(path)).plates[0]
    reference = ezc3d.c3d(str(path), extract_forceplat_data=True)["data"]["platform"][0]
    np.testing.assert_allclose(plate.force, reference["force"].T, atol=1e-9)
    np.testing.assert_allclose(plate.moment, reference["moment"].T, atol=1e-6)
    contact = ~np.isnan(plate.cop[:, 0])
    assert contact.any()
    np.testing.assert_allclose(
        plate.cop[contact], reference["center_of_pressure"].T[contact], atol=1e-4
    )


def test_moment_is_about_the_surface_centre(c3d_file: Path) -> None:
    # The wrench at the surface centre equals the force applied at the COP plus the free moment.
    plate = compute_force_plates(read_c3d(c3d_file)).plates[0]
    contact = ~np.isnan(plate.cop[:, 0])
    lever = plate.cop[contact] - plate.center
    expected = (
        np.cross(lever, plate.force[contact])
        + plate.free_moment[contact, None] * plate.rotation[:, 2]
    )
    np.testing.assert_allclose(plate.moment[contact], expected, atol=1e-6)


def test_geometry_and_point_rate_samples(c3d_file: Path) -> None:
    trial = read_c3d(c3d_file)
    plates = compute_force_plates(trial)
    plate = plates.plates[0]
    np.testing.assert_allclose(plate.center, [250.0, 200.0, 0.0])
    np.testing.assert_allclose(plate.rotation @ plate.rotation.T, np.eye(3), atol=1e-12)
    samples = plates.at_point_rate(trial.n_frames)
    assert samples.shape == (1, trial.n_frames, 10)
    ratio = round(trial.analog_rate / trial.point_rate)
    np.testing.assert_allclose(samples[0, :, :3], plate.force[::ratio][: trial.n_frames], rtol=1e-6)


def test_display_sign_points_arrows_up(c3d_file: Path) -> None:
    plate = compute_force_plates(read_c3d(c3d_file)).plates[0]
    loaded = np.abs(plate.force @ plate.rotation[:, 2]) >= 20.0
    assert np.median(plate.display_sign * plate.force[loaded, 2]) > 0


def test_trial_without_force_plates(trial_factory: Callable[..., Trial]) -> None:
    trial = trial_factory(np.ones((10, 2), dtype=bool), ["LASI", "RASI"])  # no FORCE_PLATFORM group
    plates = compute_force_plates(trial)
    assert plates.plates == [] and plates.warnings == []
    assert plates.at_point_rate(trial.n_frames).shape == (0, 10, 10)
