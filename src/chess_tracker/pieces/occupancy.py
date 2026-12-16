from warnings import deprecated

import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.const import CellState, CellColor, BOARD_SIZE, DEFAULT_CENTER_RATIO, \
    DEFAULT_VERTICAL_SHIFT_RATIO, DEFAULT_MARGIN_RATIO, EMPTY_HIGH_PERCENTILE, OCCUPANCY_LOW_PERCENTILE, \
    DEFAULT_OCC_FALLBACK_THRESHOLD, DEFAULT_OCC_DISTANCE_PERCENTILE


@deprecated("CANNY + 'Lab' combination is not currently used")
def compute_occupancy_ratio(
        cell_background: np.ndarray,
        blur_ksize: tuple[int, int] = (5, 5),
        canny_low: int = 80,
        canny_high: int = 200
) -> float:
    """
    Computes the ratio of edge pixels in a board cell as an occupancy probability score.

    Arguments:
        cell_background: Cropped cell image in BGR format.
        blur_ksize: Kernel size `(width, height)` for Gaussian blurring.
        canny_low: Lower hysteresis threshold for Canny edge detection.
        canny_high: Upper hysteresis threshold for Canny edge detection.

    Returns:
        Edge pixel ratio in the range `[0.0, 1.0]`, or `0.0` if the crop is empty.
    """
    if cell_background.size == 0:
        return 0.0

    gray = cv2.cvtColor(cell_background, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, blur_ksize, 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    edges_ratio = cv2.countNonZero(edges) / float(edges.size)
    # return cv2.countNonZero(edges) / float(edges.size)

    lab = cv2.cvtColor(cell_background, cv2.COLOR_BGR2LAB)
    l_std = np.std(lab[:, :, 0]) / 255.0
    return edges_ratio + l_std * 0.5


def compute_cell_lab(cell_crop: np.ndarray, center_ratio: float = DEFAULT_CENTER_RATIO) -> np.ndarray:
    """Computes the median `[L, a, b]` vector from the center of the cell.

    Arguments:
        cell_crop: Cropped cell image in BGR format.
        center_ratio: Fraction of the cell's width and height to retain around the center, in the range `(0.0, 1.0]`.

    Returns:
        A 1D `np.ndarray` of shape `(3,)` and dtype `float` containing the median `[L, a, b]` values.
    """
    h, w = cell_crop.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    center = cell_crop[pad_y:max(1, h - pad_y), pad_x:max(1, w - pad_x)]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(float)
    return np.median(lab.reshape(-1, 3), axis=0)


def compute_cell_distance(
        cell_crop: np.ndarray,
        reference_lab: np.ndarray,
        center_ratio: float = DEFAULT_CENTER_RATIO,
        percentile: float = DEFAULT_OCC_DISTANCE_PERCENTILE,
) -> float:
    """Computes the N-th percentile of per-pixel `[L, a, b]` distances from an empty-cell reference.

    Arguments:
        cell_crop: Cropped cell image in BGR format.
        reference_lab: Reference `[L, a, b]` color vector of an empty cell of the same color, with shape `(3,)`.
        center_ratio: Fraction of the cell's width and height to retain around the center, in the range `(0.0, 1.0]`.
        percentile: Percentile in the range `[0.0, 100.0]` applied to the per-pixel Lab distances.

    Returns:
        The computed N-th percentile Lab distance as a `float`.
    """
    h, w = cell_crop.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    center = cell_crop[pad_y:max(1, h - pad_y), pad_x:max(1, w - pad_x)]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(float)
    pixel_dists = np.linalg.norm(lab - reference_lab, axis=2)
    return float(np.percentile(pixel_dists, percentile))


def compute_empty_references(
        crops: dict[tuple[int, int], np.ndarray],
        expected_board: np.ndarray,
        center_ratio: float = DEFAULT_CENTER_RATIO,
) -> dict[CellColor, np.ndarray]:
    """Computes reference `[L, a, b]` color vectors for empty light and dark board cells.

    Arguments:
        crops: Mapping from `(row, col)` board coordinates to cropped cell images in BGR format.
        expected_board: A `BOARD_SIZE x BOARD_SIZE` array of expected `CellState` values indicating which squares are
            empty.
        center_ratio: Fraction of each cell's width and height to retain around the center when computing its Lab color,
            in the range `(0.0, 1.0]`.

    Returns:
        A dictionary mapping each `CellColor` (`LIGHT`, `DARK`) that has at least one empty sample to its median
            reference `[L, a, b]` `np.ndarray` of shape `(3,)` and dtype `float`.
    """
    empty_labs: dict[CellColor, list[np.ndarray]] = {color: [] for color in CellColor}

    for (row, col), crop in crops.items():
        if expected_board[row, col] == CellState.EMPTY:
            cell_color = CellColor.get_color_based_on_cell(row, col)
            empty_labs[cell_color].append(compute_cell_lab(crop, center_ratio=center_ratio))

    result = {}
    for color, labs in empty_labs.items():
        if labs:
            result[color] = np.median(np.stack(labs, axis=0), axis=0)
    return result


# TODO: local/adaptive thresholding in future (probably)!
def calibrate_occupancy_threshold(
        board: np.ndarray,
        expected_board: np.ndarray | None = None,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
        center_ratio: float = DEFAULT_CENTER_RATIO,
        fallback_thresh: float = DEFAULT_OCC_FALLBACK_THRESHOLD,
) -> dict[str, object]:
    """Calibrates per-cell `[L, a, b]` occupancy thresholds from a board image with a known state.

    Arguments:
        board: Rectified board image in BGR format.
        expected_board: A `BOARD_SIZE x BOARD_SIZE` array of expected `CellState` values. Defaults to
            `standard_initial_board()` if `None`.
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.
        center_ratio: Fraction of each cell's width and height to retain around the center when computing Lab
            references and distances, in the range `(0.0, 1.0]`.
        fallback_thresh: Fallback distance threshold used for a square color when either its empty or occupied score
            list is empty.

    Returns:
        A dictionary with calibrated occupancy data.

        - `"thresholds"`: A `BOARD_SIZE x BOARD_SIZE` `np.ndarray` of `float` calibrated Lab distance thresholds
            for each square.
        - `"empty_reference"`: A `dict[CellColor, np.ndarray]` mapping each `CellColor` to its median
            empty-square `[L, a, b]` reference vector.
    """
    expected_board = expected_board if expected_board is not None else standard_initial_board()
    crops: dict[tuple[int, int], np.ndarray] = {}

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crops[(row, col)] = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
    empty_reference = compute_empty_references(crops, expected_board, center_ratio=center_ratio)

    empty_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}
    occupancy_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            cell_color = CellColor.get_color_based_on_cell(row, col)
            if cell_color not in empty_reference:
                continue
            score = compute_cell_distance(crops[(row, col)], empty_reference[cell_color], center_ratio=center_ratio)

            if expected_board[row, col] == CellState.EMPTY:
                empty_scores[cell_color].append(score)
            else:
                occupancy_scores[cell_color].append(score)

    thresholds_map = np.full((BOARD_SIZE, BOARD_SIZE), fallback_thresh, dtype=float)
    thresh_by_color: dict[CellColor, float] = {}

    for color in CellColor:
        if empty_scores[color] and occupancy_scores[color]:
            empty_percentile = float(np.percentile(empty_scores[color], EMPTY_HIGH_PERCENTILE))
            occupancy_low = float(np.percentile(occupancy_scores[color], OCCUPANCY_LOW_PERCENTILE))
            thresh_by_color[color] = 0.5 * (empty_percentile + occupancy_low)
        else:
            thresh_by_color[color] = fallback_thresh

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            thresholds_map[row, col] = thresh_by_color[CellColor.get_color_based_on_cell(row, col)]

    return {
        "thresholds": thresholds_map,
        "empty_reference": empty_reference,
    }


def detect_occupancy(
        board: np.ndarray,
        thresholds: dict[str, object],
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
        center_ratio: float = DEFAULT_CENTER_RATIO,
) -> np.ndarray:
    """Detects occupied squares on a board image using calibrated Lab distance thresholds.

    Arguments:
        board: Rectified board image in BGR format.
        thresholds: Calibration dictionary containing an `"occupancy"` key mapped to the dictionary returned
            by `calibrate_occupancy_threshold` (with `"thresholds"` and `"empty_ref"` entries).
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.
        center_ratio: Fraction of each cell's width and height to retain around the center when computing Lab distances,
            in the range `(0.0, 1.0]`.

    Returns:
        A `BOARD_SIZE x BOARD_SIZE` boolean `np.ndarray` where `True` indicates
        an occupied square and `False` indicates an empty square.
    """
    occupancy_dict = thresholds["occupancy"]
    threshold_map = occupancy_dict["thresholds"]
    empty_reference = occupancy_dict["empty_reference"]

    occupied = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            cell_color = CellColor.get_color_based_on_cell(row, col)
            distance = compute_cell_distance(crop, empty_reference[cell_color], center_ratio=center_ratio)
            occupied[row, col] = distance > threshold_map[row, col]

    return occupied
