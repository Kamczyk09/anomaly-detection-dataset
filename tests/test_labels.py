"""Masks and boxes on tiny hand-made power maps."""
import numpy as np

from labels import anomaly_labels, bounding_box, instance_mask, semantic_mask


def test_threshold_is_relative_to_the_background():
    p_anomaly, p_background = np.array([[1.0, 4.0]]), np.array([[2.0, 2.0]])
    assert instance_mask(p_anomaly, p_background, 0.0).tolist() == [[False, True]]
    assert instance_mask(p_anomaly, p_background, -6.0).tolist() == [[True, True]]


def test_overlap_goes_to_the_stronger_anomaly():
    p_background = np.ones((1, 3))
    a, b = np.array([[5.0, 5.0, 0.0]]), np.array([[0.0, 9.0, 0.0]])
    assert semantic_mask([a, b], [1, 4], p_background, 0.0).tolist() == [[1, 4, 0]]


def test_bounding_box_is_tight():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:8] = True
    assert bounding_box(mask) == {"x0": 3, "y0": 2, "x1": 7, "y1": 4}


def test_hidden_anomaly_has_no_box():
    labels = anomaly_labels(np.full((4, 4), 0.5), np.ones((4, 4)), 0.0, 61.44e6)
    assert labels == {"visible": False, "mask_pixels": 0}


def test_box_in_physical_units():
    p = np.zeros((400, 400))
    p[10, 200] = 2.0
    labels = anomaly_labels(p, np.ones((400, 400)), 0.0, 61.44e6)
    assert (labels["f_lo_hz"], labels["f_hi_hz"]) == (0.0, 120e3)
    assert np.isclose(labels["t_end_s"] - labels["t_start_s"], 52.67e-6, atol=1e-8)


def test_instance_map_numbers_anomalies_from_one():
    from labels import instance_map
    p_background = np.ones((1, 4))
    a, b = np.array([[5.0, 5.0, 0.0, 0.0]]), np.array([[0.0, 9.0, 3.0, 0.0]])
    assert instance_map([a, b], p_background, 0.0).tolist() == [[1, 2, 2, 0]]
    assert instance_map([], p_background, 0.0).tolist() == [[0, 0, 0, 0]]
