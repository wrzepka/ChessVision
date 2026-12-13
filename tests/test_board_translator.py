"""
Unit tests for translating `python-chess` boards and coordinates into 8x8
`CellState` matrices used by the vision pipeline.
"""

import chess
import numpy as np
import pytest

from chess_tracker.moves.translator import (
    BoardOrientation,
    board_to_cell_matrix,
    matrix_coords_to_square,
    matrix_coords_to_square_name,
    piece_to_cell_state,
    simulate_move_to_cell_matrix,
    square_name_to_matrix_coords,
    square_to_matrix_coords,
)
from chess_tracker.pieces.board_state import (
    standard_initial_board,
)
from chess_tracker.pieces.const import BOARD_SIZE, CellState


class TestCoordinateMapping:
    """Tests for converting between `python-chess` squares and `(row, col)` indices."""

    @pytest.mark.parametrize(
        ("square", "expected_coords"),
        [
            (chess.A8, (0, 0)),
            (chess.H8, (0, 7)),
            (chess.A1, (7, 0)),
            (chess.H1, (7, 7)),
            (chess.E2, (6, 4)),
            (chess.E4, (4, 4)),
            (chess.D5, (3, 3)),
        ],
    )
    def test_square_to_matrix_coords_white_bottom(
        self,
        square: chess.Square,
        expected_coords: tuple[int, int],
    ) -> None:
        assert square_to_matrix_coords(square, BoardOrientation.WHITE_BOTTOM) == expected_coords

    @pytest.mark.parametrize(
        ("orientation", "expected_a8", "expected_h8", "expected_a1", "expected_h1"),
        [
            (BoardOrientation.WHITE_BOTTOM, (0, 0), (0, 7), (7, 0), (7, 7)),
            (BoardOrientation.WHITE_TOP, (7, 7), (7, 0), (0, 7), (0, 0)),
            (BoardOrientation.WHITE_LEFT, (0, 7), (7, 7), (0, 0), (7, 0)),
            (BoardOrientation.WHITE_RIGHT, (7, 0), (0, 0), (7, 7), (0, 7)),
        ],
    )
    def test_corners_across_all_orientations(
        self,
        orientation: BoardOrientation,
        expected_a8: tuple[int, int],
        expected_h8: tuple[int, int],
        expected_a1: tuple[int, int],
        expected_h1: tuple[int, int],
    ) -> None:
        assert square_to_matrix_coords(chess.A8, orientation) == expected_a8
        assert square_to_matrix_coords(chess.H8, orientation) == expected_h8
        assert square_to_matrix_coords(chess.A1, orientation) == expected_a1
        assert square_to_matrix_coords(chess.H1, orientation) == expected_h1

    @pytest.mark.parametrize("orientation", list(BoardOrientation))
    def test_coordinate_round_trip_is_bijection(
        self,
        orientation: BoardOrientation,
    ) -> None:
        seen_coords: set[tuple[int, int]] = set()
        for square in chess.SQUARES:
            row, col = square_to_matrix_coords(square, orientation)
            assert 0 <= row < BOARD_SIZE
            assert 0 <= col < BOARD_SIZE
            seen_coords.add((row, col))
            assert matrix_coords_to_square(row, col, orientation) == square

        assert len(seen_coords) == BOARD_SIZE * BOARD_SIZE

    def test_square_name_helpers(self) -> None:
        assert square_name_to_matrix_coords("e2") == (6, 4)
        assert square_name_to_matrix_coords("E2") == (6, 4)
        assert matrix_coords_to_square_name(6, 4) == "e2"
        assert matrix_coords_to_square_name(0, 0, BoardOrientation.WHITE_TOP) == "h1"

    @pytest.mark.parametrize("invalid_square", [-1, 64, 100])
    def test_square_to_matrix_coords_out_of_range(self, invalid_square: int) -> None:
        with pytest.raises(ValueError, match="out of range"):
            square_to_matrix_coords(invalid_square)

    @pytest.mark.parametrize(("row", "col"), [(-1, 0), (0, -1), (8, 0), (0, 8)])
    def test_matrix_coords_to_square_out_of_range(self, row: int, col: int) -> None:
        with pytest.raises(ValueError, match="out of range"):
            matrix_coords_to_square(row, col)

    def test_invalid_square_name_raises(self) -> None:
        with pytest.raises(ValueError):
            square_name_to_matrix_coords("z9")


class TestPieceToCellState:
    """Tests for collapsing `chess.Piece` objects to color-only `CellState` values."""

    def test_empty_square_maps_to_empty(self) -> None:
        assert piece_to_cell_state(None) == CellState.EMPTY

    @pytest.mark.parametrize(
        "piece_type",
        [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING],
    )
    def test_all_piece_types_collapse_to_color(self, piece_type: chess.PieceType) -> None:
        assert piece_to_cell_state(chess.Piece(piece_type, chess.WHITE)) == CellState.WHITE
        assert piece_to_cell_state(chess.Piece(piece_type, chess.BLACK)) == CellState.BLACK


class TestBoardToCellMatrix:
    """Tests for translating `chess.Board` positions into 8x8 `CellState` matrices."""

    def test_initial_board_matches_standard_initial_board(self) -> None:
        board = chess.Board()
        matrix = board_to_cell_matrix(board)

        assert matrix.shape == (BOARD_SIZE, BOARD_SIZE)
        assert matrix.dtype == object
        assert np.array_equal(matrix, standard_initial_board())

    def test_empty_board_produces_all_empty_cells(self) -> None:
        board = chess.Board(None)
        matrix = board_to_cell_matrix(board)

        expected = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
        assert np.array_equal(matrix, expected)

    def test_opening_move_updates_only_from_and_to_squares(self) -> None:
        board = chess.Board()
        board.push_san("e4")

        matrix = board_to_cell_matrix(board)
        expected = standard_initial_board()
        expected[6, 4] = CellState.EMPTY  # e2
        expected[4, 4] = CellState.WHITE  # e4

        assert np.array_equal(matrix, expected)

    def test_orientation_rotations_match_numpy_rot90(self) -> None:
        # Asymmetric mock position so all 4 rotations are distinct.
        board = chess.Board("r3k2r/pppq1ppp/2n5/3pP3/1b1P4/2N2N2/PPP2PPP/R1BQK2R w KQkq d6 0 8")

        bottom = board_to_cell_matrix(board, BoardOrientation.WHITE_BOTTOM)
        top = board_to_cell_matrix(board, BoardOrientation.WHITE_TOP)
        left = board_to_cell_matrix(board, BoardOrientation.WHITE_LEFT)
        right = board_to_cell_matrix(board, BoardOrientation.WHITE_RIGHT)

        assert np.array_equal(top, np.rot90(bottom, k=2))
        assert np.array_equal(left, np.rot90(bottom, k=-1))
        assert np.array_equal(right, np.rot90(bottom, k=1))

    def test_custom_fen_positions_for_special_moves(self) -> None:
        # En passant: White pawn on e5 captures Black pawn on d5 via e5xd6.
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        before = board_to_cell_matrix(board)
        board.push_uci("e5d6")
        after = board_to_cell_matrix(board)

        changed_coords = set(zip(*np.where(before != after)))
        expected_changed = {
            square_name_to_matrix_coords("e5"),
            square_name_to_matrix_coords("d5"),
            square_name_to_matrix_coords("d6"),
        }
        assert changed_coords == expected_changed
        assert after[square_name_to_matrix_coords("e5")] == CellState.EMPTY
        assert after[square_name_to_matrix_coords("d5")] == CellState.EMPTY
        assert after[square_name_to_matrix_coords("d6")] == CellState.WHITE

    def test_castling_changes_four_squares(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        before = board_to_cell_matrix(board)
        board.push_uci("e1g1")
        after = board_to_cell_matrix(board)

        changed_coords = set(zip(*np.where(before != after)))
        expected_changed = {
            square_name_to_matrix_coords("e1"),
            square_name_to_matrix_coords("h1"),
            square_name_to_matrix_coords("g1"),
            square_name_to_matrix_coords("f1"),
        }
        assert changed_coords == expected_changed
        assert after[square_name_to_matrix_coords("g1")] == CellState.WHITE
        assert after[square_name_to_matrix_coords("f1")] == CellState.WHITE


class TestSimulateMoveToCellMatrix:
    """Tests for non-mutating move simulation into an 8x8 `CellState` matrix."""

    def test_simulate_move_does_not_mutate_board(self) -> None:
        board = chess.Board()
        initial_fen = board.fen()
        move = chess.Move.from_uci("g1f3")

        simulated = simulate_move_to_cell_matrix(board, move)

        assert board.fen() == initial_fen
        assert len(board.move_stack) == 0
        assert simulated[square_name_to_matrix_coords("g1")] == CellState.EMPTY
        assert simulated[square_name_to_matrix_coords("f3")] == CellState.WHITE

    def test_simulate_illegal_move_raises_value_error(self) -> None:
        board = chess.Board()
        illegal_move = chess.Move.from_uci("e2e5")

        with pytest.raises(ValueError, match="not legal"):
            simulate_move_to_cell_matrix(board, illegal_move)

        assert len(board.move_stack) == 0
