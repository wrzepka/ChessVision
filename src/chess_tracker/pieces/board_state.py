import numpy as np

from chess_tracker.pieces.const import BOARD_SIZE, CellState, DEFAULT_MARGIN_RATIO, DEFAULT_VERTICAL_SHIFT_RATIO


def standard_initial_board(white_on_top: bool = False) -> np.ndarray:
    """
    Creates BOARD_SIZE x BOARD_SIZE ndarray representing the starting chess board state.
    Row 0 - 1 represents BLACK (for now)
    Row 6 - 7 represents WHITE (for now)

    Returns:
        BOARD_SIZE x BOARD_SIZE ndarray representing the starting chess board state
    """
    board = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
    top_color = CellState.WHITE if white_on_top else CellState.BLACK
    bottom_color = CellState.BLACK if white_on_top else CellState.WHITE
    board[0:2, :] = top_color
    board[6:8, :] = bottom_color
    return board


def extract_cell_crop(
        board: np.ndarray,
        row: int,
        col: int,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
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
