from enum import Enum

import numpy as np

BOARD_SIZE = 8

class CellState(Enum):
    """
    Represents the state of a cell in a chess board
    """
    EMPTY = 0
    WHITE = 1
    BLACK = 2


# TODO: build up initial board based on piece colors!
def standard_initial_board() -> np.ndarray:
    """
    Creates BOARD_SIZE x BOARD_SIZE ndarray representing the starting chess board state.
    Row 0 - 1 represents BLACK (for now)
    Row 6 - 7 represents WHITE (for now)

    Returns:
        BOARD_SIZE x BOARD_SIZE ndarray representing the starting chess board state
    """
    board = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
    board[0, :] = CellState.BLACK
    board[1, :] = CellState.BLACK
    board[6, :] = CellState.WHITE
    board[7, :] = CellState.WHITE
    return board


def extract_cell_crop(
        board: np.ndarray,
        row: int,
        col: int,
        margin_ratio: float = 0.18,
        vertical_shift_ratio: float = 0.0,
) -> np.ndarray:
    """
    Extracts cell crop from the chess board array.

    Arguments:
        board: Warped chess board image (H x W x C or H x W).
        row: Row index in range [0, BOARD_SIZE - 1].
        col: Column index in range [0, BOARD_SIZE - 1].
        margin_ratio: Inner margin trimmed on each side of the cell to avoid grid lines.
        vertical_shift_ratio: Vertical offset in cell heights (useful for angled views).

    Returns:
        Cropped sub-image for the requested cell.
    """
    h, w = board.shape[:2]
    cell_h = h / BOARD_SIZE
    cell_w = w / BOARD_SIZE

    shift_y = vertical_shift_ratio * cell_h
    y0 = int(round(row * cell_h + shift_y + cell_h * margin_ratio))
    y1 = int(round((row + 1) * cell_h + shift_y - cell_h * margin_ratio))
    x0 = int(round(col * cell_w + cell_w * margin_ratio))
    x1 = int(round((col + 1) * cell_w - cell_w * margin_ratio))

    y0 = max(0, min(h - 1, y0))
    y1 = max(y0 + 1, min(h, y1))
    x0 = max(0, min(w - 1, x0))
    x1 = max(x0 + 1, min(w, x1))

    return board[y0:y1, x0:x1]

def build_board_state(
    occupancy_map: np.ndarray,
    color_map: np.ndarray
) -> np.ndarray:
    """
    Combines occupancy map and color map into final BOARD_SIZE x BOARD_SIZE ndarray with CellState values.

    Arguments:
        occupancy_map: Boolean (or numeric) BOARD_SIZE x BOARD_SIZE array where truthy values mean an occupied cell.
        color_map: BOARD_SIZE x BOARD_SIZE array of CellState values representing detected piece color per cell.
    Returns:

    """
    result = np.where(occupancy_map.astype(bool), color_map, CellState.EMPTY)
    return result