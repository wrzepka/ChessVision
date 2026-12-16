"""Testy jednostkowe dla porównywania stanów planszy oraz różnic wizualnych pól."""

import chess
import numpy as np
import pytest

from chess_tracker.moves.diff import (
    ChangeKind,
    classify_square_change,
    compute_board_diff,
    compute_visual_cell_diff,
    count_mismatches,
    find_mismatch_coords,
)
from chess_tracker.moves.translator import (
    BoardOrientation,
    board_to_cell_matrix,
    square_name_to_matrix_coords,
)
from chess_tracker.pieces.const import BOARD_SIZE, CellState


class TestClassifySquareChange:
    """Testy klasyfikacji przejścia stanu na pojedynczym polu."""

    @pytest.mark.parametrize("state", list(CellState))
    def test_identical_states_return_none(self, state: CellState) -> None:
        assert classify_square_change(state, state) is None

    @pytest.mark.parametrize("piece_state", [CellState.WHITE, CellState.BLACK])
    def test_piece_removed_is_vacated(self, piece_state: CellState) -> None:
        assert classify_square_change(piece_state, CellState.EMPTY) == ChangeKind.VACATED

    @pytest.mark.parametrize("piece_state", [CellState.WHITE, CellState.BLACK])
    def test_piece_placed_is_occupied(self, piece_state: CellState) -> None:
        assert classify_square_change(CellState.EMPTY, piece_state) == ChangeKind.OCCUPIED

    def test_color_swap_is_color_changed(self) -> None:
        assert classify_square_change(CellState.WHITE, CellState.BLACK) == ChangeKind.COLOR_CHANGED
        assert classify_square_change(CellState.BLACK, CellState.WHITE) == ChangeKind.COLOR_CHANGED


class TestComputeBoardDiff:
    """Testy wyznaczania ustrukturyzowanej różnicy dwóch macierzy 8x8 `CellState`."""

    def test_identical_boards_produce_empty_diff_for_jadoube(self) -> None:
        board = chess.Board()
        state = board_to_cell_matrix(board)

        diff = compute_board_diff(state, state.copy())

        assert diff.is_empty
        assert diff.changed_count == 0
        assert diff.changes == ()
        assert diff.vacated == ()
        assert diff.occupied == ()
        assert diff.color_changed == ()
        assert diff.changed_coords == frozenset()
        assert diff.changed_squares == frozenset()

    def test_normal_move_produces_one_vacated_and_one_occupied(self) -> None:
        board = chess.Board()
        before = board_to_cell_matrix(board)
        board.push_san("e4")
        after = board_to_cell_matrix(board)

        diff = compute_board_diff(before, after)

        assert not diff.is_empty
        assert diff.changed_count == 2
        assert len(diff.vacated) == 1
        assert len(diff.occupied) == 1
        assert len(diff.color_changed) == 0

        assert diff.vacated[0].square == chess.E2
        assert diff.vacated[0].square_name == "e2"
        assert diff.vacated[0].before == CellState.WHITE
        assert diff.vacated[0].after == CellState.EMPTY

        assert diff.occupied[0].square == chess.E4
        assert diff.occupied[0].square_name == "e4"
        assert diff.occupied[0].before == CellState.EMPTY
        assert diff.occupied[0].after == CellState.WHITE

    def test_capture_produces_one_vacated_and_one_color_changed(self) -> None:
        board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
        before = board_to_cell_matrix(board)
        board.push_uci("e4d5")
        after = board_to_cell_matrix(board)

        diff = compute_board_diff(before, after)

        assert diff.changed_count == 2
        assert len(diff.vacated) == 1
        assert len(diff.occupied) == 0
        assert len(diff.color_changed) == 1
        assert diff.vacated[0].square == chess.E4
        assert diff.color_changed[0].square == chess.D5
        assert diff.color_changed[0].before == CellState.BLACK
        assert diff.color_changed[0].after == CellState.WHITE

    def test_en_passant_produces_two_vacated_and_one_occupied(self) -> None:
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        before = board_to_cell_matrix(board)
        board.push_uci("e5d6")
        after = board_to_cell_matrix(board)

        diff = compute_board_diff(before, after)

        assert diff.changed_count == 3
        assert {c.square for c in diff.vacated} == {chess.E5, chess.D5}
        assert {c.square for c in diff.occupied} == {chess.D6}
        assert len(diff.color_changed) == 0

    def test_castling_produces_two_vacated_and_two_occupied(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        before = board_to_cell_matrix(board)
        board.push_uci("e1g1")
        after = board_to_cell_matrix(board)

        diff = compute_board_diff(before, after)

        assert diff.changed_count == 4
        assert {c.square for c in diff.vacated} == {chess.E1, chess.H1}
        assert {c.square for c in diff.occupied} == {chess.G1, chess.F1}
        assert len(diff.color_changed) == 0

    @pytest.mark.parametrize("orientation", list(BoardOrientation))
    def test_orientation_maps_changes_to_same_chess_squares(
        self,
        orientation: BoardOrientation,
    ) -> None:
        board = chess.Board()
        before = board_to_cell_matrix(board, orientation=orientation)
        board.push_san("Nf3")
        after = board_to_cell_matrix(board, orientation=orientation)

        diff = compute_board_diff(before, after, orientation=orientation)

        assert diff.changed_squares == {chess.G1, chess.F3}
        assert diff.vacated[0].square_name == "g1"
        assert diff.occupied[0].square_name == "f3"
        assert diff.changed_coords == {
            square_name_to_matrix_coords("g1", orientation=orientation),
            square_name_to_matrix_coords("f3", orientation=orientation),
        }

    def test_invalid_shape_raises_value_error(self) -> None:
        valid = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
        invalid = np.full((7, 8), CellState.EMPTY, dtype=object)

        with pytest.raises(ValueError, match="prev_state"):
            compute_board_diff(invalid, valid)
        with pytest.raises(ValueError, match="curr_state"):
            compute_board_diff(valid, invalid)


class TestMismatchHelpers:
    """Testy funkcji pomocniczych `count_mismatches` oraz `find_mismatch_coords`."""

    def test_mismatch_count_and_coords(self) -> None:
        a = board_to_cell_matrix(chess.Board())
        b = a.copy()
        b[0, 0] = CellState.EMPTY
        b[4, 4] = CellState.WHITE

        assert count_mismatches(a, b) == 2
        assert find_mismatch_coords(a, b) == [(0, 0), (4, 4)]

    def test_mismatch_helpers_validate_shape(self) -> None:
        valid = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
        invalid = np.full((8, 7), CellState.EMPTY, dtype=object)

        with pytest.raises(ValueError, match="observed"):
            count_mismatches(invalid, valid)
        with pytest.raises(ValueError, match="expected"):
            find_mismatch_coords(valid, invalid)


class TestComputeVisualCellDiff:
    """Testy opcjonalnego obliczania różnicy wizualnej na poziomie pojedynczych pól."""

    def test_identical_images_return_zeros(self) -> None:
        img = np.full((160, 160, 3), 120, dtype=np.uint8)
        scores = compute_visual_cell_diff(img, img.copy(), margin_ratio=0.2)

        assert scores.shape == (BOARD_SIZE, BOARD_SIZE)
        assert np.allclose(scores, 0.0)

    def test_single_changed_cell_stands_out(self) -> None:
        prev_img = np.zeros((160, 160, 3), dtype=np.uint8)
        curr_img = prev_img.copy()
        # Pole (2, 3) zajmuje obszar y=[40:60), x=[60:80)
        curr_img[40:60, 60:80, :] = 100

        scores = compute_visual_cell_diff(prev_img, curr_img, margin_ratio=0.2)

        assert scores[2, 3] == pytest.approx(100.0)
        scores_copy = scores.copy()
        scores_copy[2, 3] = 0.0
        assert np.allclose(scores_copy, 0.0)

    def test_grayscale_images_supported(self) -> None:
        prev_img = np.zeros((80, 80), dtype=np.uint8)
        curr_img = prev_img.copy()
        curr_img[0:10, 0:10] = 50

        scores = compute_visual_cell_diff(prev_img, curr_img, margin_ratio=0.1)

        assert scores[0, 0] == pytest.approx(50.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        img_a = np.zeros((80, 80, 3), dtype=np.uint8)
        img_b = np.zeros((80, 80), dtype=np.uint8)

        with pytest.raises(ValueError, match="identyczny kształt"):
            compute_visual_cell_diff(img_a, img_b)
        with pytest.raises(ValueError, match="margin_ratio"):
            compute_visual_cell_diff(img_a, img_a, margin_ratio=0.5)
        with pytest.raises(ValueError, match="co najmniej"):
            small = np.zeros((4, 4), dtype=np.uint8)
            compute_visual_cell_diff(small, small)
