from enum import Enum

import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    CellState,
    extract_cell_crop,
    standard_initial_board,
)

BOARD_SIZE = 8


class CellColor(Enum):
    """
    Represents color of the cell.
    """
    LIGHT = 0
    DARK = 1

    @classmethod
    def get_color_based_on_cell(cls, row: int, col: int) -> "CellColor":
        """
        Gets SquareColor value based on localization of the cell.

        Arguments:
            row: row of the cell.
            col: column of the cell.

        Returns:
            SquareColor value.
        """
        return cls.LIGHT if (row + col) % 2 == 0 else cls.DARK


def compute_occupancy_ratio(
        cell_background: np.ndarray,
        blur_ksize: tuple[int, int] = (5, 5),
        canny_low: int = 80,
        canny_high: int = 200
) -> float:
    """
    #TODO: OUTDATED DOCS
    Computes the ratio of edge pixels in a board cell as an occupancy probability score.

    #TODO: better docs - flow explanation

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


# TODO: local/adaptive thresholding in future (probably)!
def calibrate_occupancy_threshold(
        board: np.ndarray,
        expected_board: np.ndarray | None = None,
        margin_ratio: float = 0.18,
        vertical_shift_ratio: float = 0.0,
        fallback_thresh: float = 0.15,
) -> np.ndarray:
    """
    #TODO: OUTDATED DOCS
    Calibrates the occupancy threshold from a board image with a known state

    #TODO: better docs - flow explanation

    Arguments:
        board: Rectified board image in BGR format.
        expected_board: An `BOARD_SIZE x BOARD_SIZE` array of expected `CellState` values. Defaults to
            `standard_initial_board()` if `None`.
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.
        fallback_thresh: Fallback threshold returned when either the empty or
            occupied score list is empty.

    Returns:
        The calibrated occupancy threshold, or `fallback_thresh` if calibration
        cannot be performed.
    """

    expected_board = expected_board if expected_board is not None else standard_initial_board()

    empty_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}
    occupancy_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            score = compute_occupancy_ratio(crop)
            cell_color = CellColor.get_color_based_on_cell(row, col)

            if expected_board[row, col] == CellState.EMPTY:
                empty_scores[cell_color].append(score)
            else:
                occupancy_scores[cell_color].append(score)

    thresholds_map = np.full((BOARD_SIZE, BOARD_SIZE), fallback_thresh, dtype=float)
    thresh_by_color: dict[CellColor, float] = {}

    for color in CellColor:
        if empty_scores[color] and occupancy_scores[color]:
            empty_percentile = float(np.percentile(empty_scores[color], 95))
            occupancy_median = float(np.median(occupancy_scores[color]))
            thresh_by_color[color] = 0.5 * (empty_percentile + occupancy_median)
        else:
            thresh_by_color[color] = fallback_thresh

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            thresholds_map[row, col] = thresh_by_color[CellColor.get_color_based_on_cell(row, col)]

    return thresholds_map


def detect_occupancy(
        board: np.ndarray,
        thresholds: dict[str, float | np.ndarray],
        margin_ratio: float = 0.18,
        vertical_shift_ratio: float = 0.0,
) -> np.ndarray:
    """
    Detects occupied cells across the board using a given occupancy threshold.

    #TODO: better docs - flow explanation

    Arguments:
        board: Rectified board image in BGR format.
        thresholds: Dictionary of detection thresholds containing the `"occupancy"`
            key.
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.

    Returns:
        A boolean `np.ndarray` of shape `(BOARD_SIZE, BOARD_SIZE)` where `True` indicates an
        occupied square.
    """
    occupancy_threshold = thresholds["occupancy"]
    occupied = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    if np.ndim(occupancy_threshold) == 2:
        threshold_map = occupancy_threshold
    else:
        threshold_map = np.full((BOARD_SIZE, BOARD_SIZE), float(occupancy_threshold), dtype=float)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            occupied[row, col] = compute_occupancy_ratio(crop) > occupancy_threshold[row, col]

    return occupied
