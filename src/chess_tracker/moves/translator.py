"""
Narzędzia tłumaczące reprezentację planszy z `python-chess` na macierz 8x8
wartości `CellState` używaną przez potok wizyjny (oraz w drugą stronę dla współrzędnych).
"""

from enum import Enum
import logging

import chess
import numpy as np

from chess_tracker.pieces.board_state import BOARD_SIZE, CellState

logger = logging.getLogger(__name__)


class BoardOrientation(Enum):
    """
    Określa orientację fizycznej szachownicy na wyprostowanym obrazie z kamery
    skierowanej z góry.

    Każda wartość wskazuje krawędź macierzy 8x8, przy której stoją początkowe
    linie białych (linie 1 i 2):
    - `WHITE_BOTTOM`: Linia 8 w wierszu 0, linia 1 w wierszu 7, kolumna `a` w kolumnie 0.
    - `WHITE_TOP`: Obrót o 180 stopni (linia 1 w wierszu 0, kolumna `h` w kolumnie 0).
    - `WHITE_LEFT`: Obrót o 90 stopni zgodnie z ruchem wskazówek zegara (linia 1 w kolumnie 0, kolumna `a` w wierszu 0).
    - `WHITE_RIGHT`: Obrót o 90 stopni przeciwnie do ruchu wskazówek zegara (linia 1 w kolumnie 7, kolumna `h` w wierszu 0).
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
    Konwertuje indeks pola z `python-chess` (0..63) na współrzędne macierzy 8x8.

    Argumenty:
        square: Indeks pola `python-chess` (`chess.A1` = 0 do `chess.H8` = 63).
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Krotkę `(row, col)` z indeksami w zakresie `[0, BOARD_SIZE - 1]`.

    Wyjątki:
        ValueError: Jeśli `square` jest poza zakresem `[0, 63]` lub `orientation`
            nie jest obsługiwana.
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
    Konwertuje współrzędne macierzy 8x8 `(row, col)` na indeks pola w `python-chess`.

    Argumenty:
        row: Indeks wiersza w zakresie `[0, BOARD_SIZE - 1]`.
        col: Indeks kolumny w zakresie `[0, BOARD_SIZE - 1]`.
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Odpowiadający indeks pola `python-chess` (`0..63`).

    Wyjątki:
        ValueError: Jeśli `row` lub `col` jest poza zakresem `[0, BOARD_SIZE - 1]`
            albo `orientation` nie jest obsługiwana.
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
    Konwertuje notację algebraiczną pola (np. `"e2"`) na współrzędne macierzy `(row, col)`.

    Argumenty:
        square_name: Współrzędna w notacji algebraicznej `"a1"`..`"h8"` (wielkość liter bez znaczenia).
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Krotkę `(row, col)` z indeksami w zakresie `[0, BOARD_SIZE - 1]`.

    Wyjątki:
        ValueError: Jeśli `square_name` nie jest poprawną nazwą pola szachowego.
    """
    square = chess.parse_square(square_name.lower())
    return square_to_matrix_coords(square, orientation=orientation)


def matrix_coords_to_square_name(
    row: int,
    col: int,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> str:
    """
    Konwertuje współrzędne macierzy `(row, col)` na notację algebraiczną pola (np. `"e2"`).

    Argumenty:
        row: Indeks wiersza w zakresie `[0, BOARD_SIZE - 1]`.
        col: Indeks kolumny w zakresie `[0, BOARD_SIZE - 1]`.
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Nazwę pola w notacji algebraicznej z zakresu `"a1"`..`"h8"`.

    Wyjątki:
        ValueError: Jeśli `row` lub `col` jest poza zakresem `[0, BOARD_SIZE - 1]`.
    """
    square = matrix_coords_to_square(row, col, orientation=orientation)
    return chess.square_name(square)


def piece_to_cell_state(piece: chess.Piece | None) -> CellState:
    """
    Mapuje bierkę z `python-chess` (lub `None`) na stan pola `CellState` z potoku wizyjnego.

    Typy bierek (pion, skoczek, wieża itd.) są celowo sprowadzane wyłącznie
    do stanu zajętości i koloru (`WHITE`, `BLACK` lub `EMPTY`).

    Argumenty:
        piece: Obiekt `chess.Piece` zajmujący pole albo `None`, jeśli pole jest puste.

    Zwraca:
        `CellState.EMPTY` gdy `piece` to `None`, `CellState.WHITE` dla białych
        bierek lub `CellState.BLACK` dla czarnych bierek.
    """
    if piece is None:
        return CellState.EMPTY
    return CellState.WHITE if piece.color == chess.WHITE else CellState.BLACK


def board_to_cell_matrix(
    board: chess.Board,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> np.ndarray:
    """
    Tłumaczy obiekt `chess.Board` z `python-chess` na macierz 8x8 wartości `CellState`.

    Argumenty:
        board: Bieżący stan partii w `chess.Board`.
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Tablicę `np.ndarray` o kształcie `(BOARD_SIZE, BOARD_SIZE)` (`dtype=object`)
        z wartościami `CellState`, zgodną z kontraktem potoku wizyjnego.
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
    Wyznacza macierz 8x8 wartości `CellState` po wykonaniu ruchu `move`
    na planszy `board`, bez modyfikowania przekazanego obiektu `board`.

    Argumenty:
        board: Bieżący stan partii w `chess.Board` (pozostaje niezmieniony).
        move: Kandydat ruchu `chess.Move` do zasymulowania.
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.
        validate_legal: Jeśli `True`, zgłasza `ValueError`, gdy `move` nie jest
            legalny w pozycji `board`.

    Zwraca:
        Tablicę `np.ndarray` o kształcie `(BOARD_SIZE, BOARD_SIZE)` (`dtype=object`)
        z wartościami `CellState` reprezentującą planszę po ruchu `move`.

    Wyjątki:
        ValueError: Jeśli `validate_legal` ma wartość `True`, a ruch `move` jest
            nielegalny w pozycji `board`.
    """
    if validate_legal and not board.is_legal(move):
        raise ValueError(f"Move {move.uci()} is not legal in position {board.fen()}")

    board.push(move)
    try:
        return board_to_cell_matrix(board, orientation=orientation)
    finally:
        board.pop()
