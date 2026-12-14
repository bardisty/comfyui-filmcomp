import numpy as np

from filmcomp.camera import _native_frame, _pixel_scale, _shifted


def test_pixel_center_mapping_with_camera_and_margins():
    track = {"matrices": [[[1, 0, 2], [0, 1, -1], [0, 0, 1]]]}
    transform = _pixel_scale(2, 2) @ np.linalg.inv(_shifted(track, 0, 8, 8))
    np.testing.assert_allclose(transform @ [12, 10, 1], [4.5, 6.5, 1])


def test_native_plate_unchanged_outside_mask():
    plate = np.random.default_rng(0).random((64, 80, 3), dtype=np.float32)
    finished = np.ones((32, 40, 3), np.float32)
    mask = np.zeros((32, 40), np.float32)
    mask[10:20, 12:25] = 1
    result = _native_frame(plate, finished, mask, _pixel_scale(2, 2))
    np.testing.assert_array_equal(result[:, :12], plate[:, :12])
    np.testing.assert_allclose(result[27, 32], 1)


def test_moving_crop_preserves_fine_detail_and_holdout():
    plate = np.full((64, 80, 3), 0.5, np.float32)
    finished = plate[::2, ::2].copy()
    crop = np.full((32, 32, 3), 0.5, np.float32)
    crop[::2] = 0.8
    crop[1::2] = 0.2
    mask = np.zeros((32, 40), np.float32)
    for x in (2, 22):
        detail = (crop, mask.copy(), x, 8, 16, 16)
        result = _native_frame(plate, finished, mask, _pixel_scale(2, 2), detail)
        np.testing.assert_array_equal(result, plate)
        detail[1][8:24, x:x + 16] = 1
        result = _native_frame(plate, finished, mask, _pixel_scale(2, 2), detail)
        assert result[30, 2*x + 16, 0] > 0.7
        assert result[31, 2*x + 16, 0] < 0.3
        np.testing.assert_array_equal(result[:10], plate[:10])
