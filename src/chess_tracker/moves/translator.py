"""
Translation utilities between `python-chess` board representations and the 8x8
`CellState` matrix used by the vision pipeline.
"""

from enum import Enum
import logging

import chess
import numpy as np

from chess_tracker.pieces.board_state import BOARD_SIZE, CellState

logger = logging.getLogger(__name__)


class BoardOrientation(Enum):
    """
    Defines how the physical chessboard is oriented in the rectified top-down
    camera image.

    Each member indicates which edge of the 8x8 matrix contains White's home
    ranks (ranks 1 and 2):
    - `WHITE_BOTTOM`: Rank 8 at row 0, rank 1 at row 7, file `a` at col 0.
    - `WHITE_TOP`: 180-degree rotation (rank 1 at row 0, file `h` at col 0).
    - `WHITE_LEFT`: 90-degree clockwise rotation (rank 1 at col 0, file `a` at row 0).
    - `WHITE_RIGHT`: 90-degree counter-clockwise rotation (rank 1 at col 7, file `h` at row 0).
    """

    WHITE_BOTTOM = "white_bottom"
    WHITE_TOP = "white_top"
    WHITE_LEFT = "white_left"
    WHITE_RIGHT = "white_right"


def square_to_matrix_coords(
    square: chess.Square,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> tuple[int, int]:
    """
    Converts a `python-chess` square index (0..63) to 8x8 matrix coordinates.

    Arguments:
        square: `python-chess` square index (`chess.A1` = 0 through `chess.H8` = 63).
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.

    Returns:
        A `(row, col)` tuple with indices in `[0, BOARD_SIZE - 1]`.

    Raises:
        ValueError: If `square` is outside `[0, 63]` or `orientation` is unsupported.
    """
    if not (0 <= square < BOARD_SIZE * BOARD_SIZE):
        raise ValueError(f"Square index out of range [0, 63]: {square}")

    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    max_idx = BOARD_SIZE - 1

    if orientation == BoardOrientation.WHITE_BOTTOM:
        return (max_idx - rank_idx, file_idx)
    if orientation == BoardOrientation.WHITE_TOP:
        return (rank_idx, max_idx - file_idx)
    if orientation == BoardOrientation.WHITE_LEFT:
        return (file_idx, rank_idx)
    if orientation == BoardOrientation.WHITE_RIGHT:
        return (max_idx - file_idx, max_idx - rank_idx)

    raise ValueError(f"Unsupported board orientation: {orientation}")


def matrix_coords_to_square(
    row: int,
    col: int,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> chess.Square:
    """
    Converts 8x8 matrix coordinates `(row, col)` to a `python-chess` square index.

    Arguments:
        row: Row index in `[0, BOARD_SIZE - 1]`.
        col: Column index in `[0, BOARD_SIZE - 1]`.
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.

    Returns:
        Corresponding `python-chess` square index (`0..63`).

    Raises:
        ValueError: If `row` or `col` is outside `[0, BOARD_SIZE - 1]` or
            `orientation` is unsupported.
    """
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(
            f"Matrix coordinates out of range [0, {BOARD_SIZE - 1}]: ({row}, {col})"
        )

    max_idx = BOARD_SIZE - 1

    if orientation == BoardOrientation.WHITE_BOTTOM:
        file_idx, rank_idx = col, max_idx - row
    elif orientation == BoardOrientation.WHITE_TOP:
        file_idx, rank_idx = max_idx - col, row
    elif orientation == BoardOrientation.WHITE_LEFT:
        file_idx, rank_idx = row, col
    elif orientation == BoardOrientation.WHITE_RIGHT:
        file_idx, rank_idx = max_idx - row, max_idx - col
    else:
        raise ValueError(f"Unsupported board orientation: {orientation}")

    return chess.square(file_idx, rank_idx)


def square_name_to_matrix_coords(
    square_name: str,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> tuple[int, int]:
    """
    Converts algebraic square notation (e.g. `"e2"`) to `(row, col)` matrix coordinates.

    Arguments:
        square_name: Algebraic coordinate string in `"a1"`..`"h8"` (case-insensitive).
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.

    Returns:
        A `(row, col)` tuple with indices in `[0, BOARD_SIZE - 1]`.

    Raises:
        ValueError: If `square_name` is not a valid algebraic square.
    """
    square = chess.parse_square(square_name.lower())
    return square_to_matrix_coords(square, orientation=orientation)


def matrix_coords_to_square_name(
    row: int,
    col: int,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> str:
    """
    Converts `(row, col)` matrix coordinates to algebraic square notation (e.g. `"e2"`).

    Arguments:
        row: Row index in `[0, BOARD_SIZE - 1]`.
        col: Column index in `[0, BOARD_SIZE - 1]`.
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.

    Returns:
        Algebraic square name in `"a1"`..`"h8"`.

    Raises:
        ValueError: If `row` or `col` is outside `[0, BOARD_SIZE - 1]`.
    """
    square = matrix_coords_to_square(row, col, orientation=orientation)
    return chess.square_name(square)


def piece_to_cell_state(piece: chess.Piece | None) -> CellState:
    """
    Maps a `python-chess` piece (or `None`) to the vision pipeline's `CellState`.

    Piece types (pawn, knight, rook, etc.) are intentionally collapsed into
    color-only occupancy states (`WHITE`, `BLACK`, or `EMPTY`).

    Arguments:
        piece: `chess.Piece` occupying a square, or `None` if the square is empty.

    Returns:
        `CellState.EMPTY` when `piece` is `None`, `CellState.WHITE` for white
        pieces, or `CellState.BLACK` for black pieces.
    """
    if piece is None:
        return CellState.EMPTY
    return CellState.WHITE if piece.color == chess.WHITE else CellState.BLACK


def board_to_cell_matrix(
    board: chess.Board,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> np.ndarray:
    """
    Translates a `python-chess` `Board` into an 8x8 `CellState` matrix.

    Arguments:
        board: Current `chess.Board` game state.
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.

    Returns:
        A `(BOARD_SIZE, BOARD_SIZE)` `np.ndarray` (`dtype=object`) of `CellState`
        values matching the vision pipeline contract.
    """
    matrix = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)

    for square, piece in board.piece_map().items():
        row, col = square_to_matrix_coords(square, orientation=orientation)
        matrix[row, col] = piece_to_cell_state(piece)

    logger.debug(
        "Translated chess.Board (FEN=%s) to %dx%d CellState matrix (orientation=%s).",
        board.fen(),
        BOARD_SIZE,
        BOARD_SIZE,
        orientation.value,
    )
    return matrix


def simulate_move_to_cell_matrix(
    board: chess.Board,
    move: chess.Move,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
    validate_legal: bool = True,
) -> np.ndarray:
    """
    Computes the 8x8 `CellState` matrix that would result from playing `move`
    on `board`, without mutating `board`.

    Arguments:
        board: Current `chess.Board` game state (left unchanged).
        move: Candidate `chess.Move` to simulate.
        orientation: Orientation of the chessboard in the rectified 8x8 matrix.
        validate_legal: If `True`, raises `ValueError` when `move` is not legal
            in `board`.

    Returns:
        A `(BOARD_SIZE, BOARD_SIZE)` `np.ndarray` (`dtype=object`) of `CellState`
        values representing the board after `move`.

    Raises:
        ValueError: If `validate_legal` is `True` and `move` is illegal in `board`.
    """
    if validate_legal and not board.is_legal(move):
        raise ValueError(f"Move {move.uci()} is not legal in position {board.fen()}")

    board.push(move)
    try:
        return board_to_cell_matrix(board, orientation=orientation)
    finally:
        board.pop()
