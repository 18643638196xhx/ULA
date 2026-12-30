import numpy as np

from adapters.container_clearance import ContainerOpening, contained_observation, vertical_clearance


def opening():
    return ContainerOpening(np.eye(4), np.array([.07, .105]), np.array([-.06, -.095]),
                            np.array([.06, .095]), .75, .86)


def floor():
    x, y = np.meshgrid(np.linspace(-.062, .062, 42), np.linspace(-.096, .096, 64))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .75)))


def release_position(x=0.):
    pose = np.eye(4)
    pose[:3, 3] = [x, .048, .815]
    return pose


def check(points, pose):
    return vertical_clearance(opening(), points, pose, pose[:3, 3] + [0., 0., .055],
                              .022, .042, .10)


def test_clear_visible_pocket_allows_release():
    clear, audit = check(floor(), release_position())
    assert clear and audit["floor_samples"] >= 12


def test_handle_in_drop_column_blocks_release():
    rail = np.array([[x, .048, .904] for x in np.linspace(-.04, .04, 31)])
    clear, audit = check(np.vstack([floor(), rail]), release_position())
    assert not clear and audit["obstructing_object_points"] > 0


def test_seen_floor_and_wall_clearance_are_required():
    assert not check(np.array([[.12, .12, .75]]), release_position())[0]
    assert not check(floor(), release_position(x=.047))[0]


def test_containment_requires_low_surface_inside_basket():
    cup_surface = np.repeat([[0., .044, .785], [.01, .053, .800]], 20, axis=0)
    assert contained_observation(opening(), cup_surface)
    assert not contained_observation(opening(), cup_surface + [0., 0., .085])
    assert not contained_observation(opening(), cup_surface + [0., .085, 0.])
