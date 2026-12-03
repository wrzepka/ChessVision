import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    CellState,
    extract_cell_crop,
    standard_initial_board,
)

BOARD_SIZE = 8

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
    edges_ratio =  cv2.countNonZero(edges) / float(edges.size)
    # return cv2.countNonZero(edges) / float(edges.size)

    lab = cv2.cvtColor(cell_background, cv2.COLOR_BGR2LAB)
    l_std = np.std(lab[:,:,0]) / 255.0
    return edges_ratio + l_std * 0.5

#TODO: local thresholding in future (probably)!
def calibrate_occupancy_threshold(
    board: np.ndarray,
    expected_board: np.ndarray | None = None,
    margin_ratio: float = 0.18,
    vertical_shift_ratio: float = 0.0,
    fallback_thresh: float = 100.0,
) -> float:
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

    empty_scores: list[float] = []
    occupancy_scores: list[float] = []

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

            if expected_board[row, col] == CellState.EMPTY:
                empty_scores.append(score)
            else:
                occupancy_scores.append(score)

    if empty_scores and occupancy_scores:
        # return 0.5 * (float(np.median(empty_scores)) + float(np.median(occupancy_scores)))
        return float(np.percentile(empty_scores, 94))
    return fallback_thresh

def detect_occupancy(
    board: np.ndarray,
    thresholds: dict[str, float],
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
    occupied =np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            occupied[row, col] = compute_occupancy_ratio(crop) > occupancy_threshold

    return occupied