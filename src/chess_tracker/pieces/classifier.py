import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.const import CellState, BOARD_SIZE, DEFAULT_CENTER_RATIO, DEFAULT_MARGIN_RATIO, \
    DEFAULT_VERTICAL_SHIFT_RATIO, DEFAULT_COLOR_FALLBACK_THRESHOLD


def compute_piece_brightness(
        cell_background: np.ndarray,
        center_ratio: float = DEFAULT_CENTER_RATIO,
) -> float:
    """
    Compute the median perceptual brightness of the central region of a cell crop.

    #TODO: better docs - flow explanation

    Arguments:
        cell_background: Cropped board cell image in BGR format.
        center_ratio: Fraction of width and height kept in the center crop.
    Returns:
        Median `L` channel brightness as a `float`, or `0.0` if `cell_background`
        is empty.
    """
    if cell_background.size == 0:
        return 0.0

    h, w = cell_background.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    cy0, cy1 = max(0, pad_y), max(1, h - pad_y)
    cx0, cx1 = max(0, pad_x), max(1, w - pad_x)

    center = cell_background[cy0:cy1, cx0:cx1]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)

    return float(np.median(l_channel))


# TODO: local thresholding in future (probably)!
def calibrate_color_threshold(
        board: np.ndarray,
        expected_board: np.ndarray | None = None,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
        fallback_thresh: float = DEFAULT_COLOR_FALLBACK_THRESHOLD,
) -> float:
    """
    Calibrate the brightness threshold separating white and black pieces

    #TODO: better docs - flow explanation

    Arguments:
        board: Rectified board image in BGR format.
        expected_board: An `BOARD_SIZE x BOARD_SIZE` array of expected `CellState` values. Defaults to
            `standard_initial_board()` when `None`.
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.
        fallback_thresh: Fallback threshold returned when either white or black
            piece samples are missing.

    Returns:
        Calibrated color threshold as a `float`, or `fallback_thresh` if no
        samples exist for either piece color.
    """
    if expected_board is None:
        expected_board = standard_initial_board()

    white_scores: list[float] = []
    black_scores: list[float] = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            state = expected_board[row, col]
            if state not in (CellState.WHITE, CellState.BLACK):
                continue

            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            brightness = compute_piece_brightness(crop)

            if state == CellState.WHITE:
                white_scores.append(brightness)
            elif state == CellState.BLACK:
                black_scores.append(brightness)

    if white_scores and black_scores:
        return 0.5 * (float(np.median(white_scores)) + float(np.median(black_scores)))
    return fallback_thresh


def classify_piece_color(
        cell_background: np.ndarray,
        thresholds: dict[str, float],
) -> CellState:
    """
    Classify a piece's color as white or black based on cell brightness.

    Arguments:
        cell_background: Cropped board cell image in BGR format.
        thresholds: Threshold dictionary containing the `"color"` brightness cutoff.

    Returns:
        `CellState.WHITE` if brightness is greater than or equal to
        `thresholds["color"]`, otherwise `CellState.BLACK`.
    """
    brightness = compute_piece_brightness(cell_background)
    return CellState.WHITE if brightness >= thresholds["color"] else CellState.BLACK


def classify_piece_colors(
        board: np.ndarray,
        thresholds: dict[str, float],
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
) -> np.ndarray:
    """
    Classify piece color across every square on the board.

    Arguments:
        board: Rectified board image in BGR format.
        thresholds: Threshold dictionary containing the `"color"` brightness cutoff.
        margin_ratio: Margin ratio trimmed from cell borders in `extract_cell_crop`.
        vertical_shift_ratio: Vertical shift ratio applied in `extract_cell_crop`.

    Returns:
        An `BOARD_SIZE x BOARD_SIZE` object `np.ndarray` populated with `CellState` values.
    """
    colors = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            colors[row, col] = classify_piece_color(crop, thresholds=thresholds)
    return colors
