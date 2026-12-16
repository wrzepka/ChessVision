"""Narzędzia do porównywania stanów planszy i wykrywania zmian pól między stabilnymi klatkami."""

from dataclasses import dataclass
from enum import Enum
import logging

import chess
import numpy as np

from chess_tracker.moves.translator import BoardOrientation, matrix_coords_to_square
from chess_tracker.pieces.const import BOARD_SIZE, CellState

logger = logging.getLogger(__name__)


class ChangeKind(Enum):
    """Określa rodzaj zmiany stanu pojedynczego pola między dwoma stanami planszy."""

    VACATED = "vacated"
    OCCUPIED = "occupied"
    COLOR_CHANGED = "color_changed"


@dataclass(frozen=True)
class SquareChange:
    """Opisuje zmianę stanu zaobserwowaną na pojedynczym polu szachownicy.

    Atrybuty:
        row: Indeks wiersza w macierzy z zakresu `[0, BOARD_SIZE - 1]`.
        col: Indeks kolumny w macierzy z zakresu `[0, BOARD_SIZE - 1]`.
        square: Odpowiadający indeks pola w `python-chess` (`0..63`).
        square_name: Algebraiczna nazwa pola z zakresu `"a1"`..`"h8"`.
        before: Poprzedni stan `CellState` na tym polu.
        after: Bieżący stan `CellState` na tym polu.
        kind: Kierunek/rodzaj zaobserwowanej zmiany.
    """

    row: int
    col: int
    square: chess.Square
    square_name: str
    before: CellState
    after: CellState
    kind: ChangeKind


@dataclass(frozen=True)
class BoardDiff:
    """Ustrukturyzowana różnica między dwiema macierzami 8x8 typu `CellState`.

    Atrybuty:
        changes: Wszystkie zmienione pola w kolejności wierszowej (row-major).
        vacated: Pola zmienione z zajętego (`WHITE`/`BLACK`) na `EMPTY`.
        occupied: Pola zmienione z `EMPTY` na zajęte (`WHITE`/`BLACK`).
        color_changed: Pola, na których zmienił się kolor bierki (`WHITE` <-> `BLACK`).
    """

    changes: tuple[SquareChange, ...]
    vacated: tuple[SquareChange, ...]
    occupied: tuple[SquareChange, ...]
    color_changed: tuple[SquareChange, ...]

    @property
    def is_empty(self) -> bool:
        """Zwraca `True`, gdy żadne pole nie uległo zmianie (np. po *j'adoube*)."""
        return len(self.changes) == 0

    @property
    def changed_count(self) -> int:
        """Zwraca łączną liczbę pól, których stan uległ zmianie."""
        return len(self.changes)

    @property
    def changed_coords(self) -> frozenset[tuple[int, int]]:
        """Zwraca zbiór współrzędnych macierzy `(row, col)` zmienionych pól."""
        return frozenset((change.row, change.col) for change in self.changes)

    @property
    def changed_squares(self) -> frozenset[chess.Square]:
        """Zwraca zbiór indeksów pól `python-chess`, które uległy zmianie."""
        return frozenset(change.square for change in self.changes)


def validate_state_matrix(matrix: np.ndarray, name: str) -> None:
    """Sprawdza, czy macierz stanu planszy ma kształt `(BOARD_SIZE, BOARD_SIZE)`.

    Argumenty:
        matrix: Tablica do walidacji.
        name: Nazwa parametru używana w komunikacie błędu.

    Rzuca:
        ValueError: Gdy `matrix` nie ma kształtu `(BOARD_SIZE, BOARD_SIZE)`.
    """
    expected_shape = (BOARD_SIZE, BOARD_SIZE)
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Oczekiwano kształtu {expected_shape} dla `{name}`, otrzymano {matrix.shape}"
        )


def classify_square_change(before: CellState, after: CellState) -> ChangeKind | None:
    """Klasyfikuje przejście między dwiema wartościami `CellState` na pojedynczym polu.

    Argumenty:
        before: Poprzedni stan pola.
        after: Bieżący stan pola.

    Zwraca:
        Wartość `ChangeKind` opisującą zmianę lub `None`, gdy `before == after`.
    """
    if before == after:
        return None
    if after == CellState.EMPTY:
        return ChangeKind.VACATED
    if before == CellState.EMPTY:
        return ChangeKind.OCCUPIED
    return ChangeKind.COLOR_CHANGED


def compute_board_diff(
    prev_state: np.ndarray,
    curr_state: np.ndarray,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
) -> BoardDiff:
    """Porównuje poprzednią i bieżącą macierz 8x8 `CellState` i zwraca wszystkie zmiany pól.

    Gdy obie macierze są identyczne (np. po j'adoube), zwrócony obiekt `BoardDiff`
    ma `is_empty == True` i nie generuje kandydata ruchu.

    Argumenty:
        prev_state: Poprzednia macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.
        curr_state: Bieżąca macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.
        orientation: Orientacja szachownicy w wyprostowanej macierzy 8x8.

    Zwraca:
        Obiekt `BoardDiff` ze zmienionymi polami pogrupowanymi według rodzaju zmiany.

    Rzuca:
        ValueError: Gdy którakolwiek macierz nie ma kształtu `(BOARD_SIZE, BOARD_SIZE)`.
    """
    validate_state_matrix(prev_state, "prev_state")
    validate_state_matrix(curr_state, "curr_state")

    changes: list[SquareChange] = []
    vacated: list[SquareChange] = []
    occupied: list[SquareChange] = []
    color_changed: list[SquareChange] = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            before = prev_state[row, col]
            after = curr_state[row, col]
            kind = classify_square_change(before, after)
            if kind is None:
                continue

            square = matrix_coords_to_square(row, col, orientation=orientation)
            change = SquareChange(
                row=row,
                col=col,
                square=square,
                square_name=chess.square_name(square),
                before=before,
                after=after,
                kind=kind,
            )
            changes.append(change)
            if kind == ChangeKind.VACATED:
                vacated.append(change)
            elif kind == ChangeKind.OCCUPIED:
                occupied.append(change)
            else:
                color_changed.append(change)

    diff = BoardDiff(
        changes=tuple(changes),
        vacated=tuple(vacated),
        occupied=tuple(occupied),
        color_changed=tuple(color_changed),
    )

    if diff.is_empty:
        logger.debug("Nie wykryto zmian stanu planszy.")
    else:
        logger.debug(
            "Wykryto %d zmienionych pól (vacated=%d, occupied=%d, color_changed=%d).",
            diff.changed_count,
            len(diff.vacated),
            len(diff.occupied),
            len(diff.color_changed),
        )
    return diff


def count_mismatches(observed: np.ndarray, expected: np.ndarray) -> int:
    """Zlicza pola, na których dwie macierze 8x8 `CellState` różnią się od siebie.

    Argumenty:
        observed: Zaobserwowana macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.
        expected: Oczekiwana macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.

    Zwraca:
        Liczba niezgodnych pól w zakresie `[0, BOARD_SIZE * BOARD_SIZE]`.

    Rzuca:
        ValueError: Gdy którakolwiek macierz nie ma kształtu `(BOARD_SIZE, BOARD_SIZE)`.
    """
    validate_state_matrix(observed, "observed")
    validate_state_matrix(expected, "expected")
    return int(np.sum(observed != expected))


def find_mismatch_coords(
    observed: np.ndarray,
    expected: np.ndarray,
) -> list[tuple[int, int]]:
    """Wyznacza wszystkie współrzędne `(row, col)`, na których dwie macierze 8x8 `CellState` się różnią.

    Argumenty:
        observed: Zaobserwowana macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.
        expected: Oczekiwana macierz `(BOARD_SIZE, BOARD_SIZE)` wartości `CellState`.

    Zwraca:
        Lista krotek `(row, col)` w kolejności wierszowej, gdzie `observed != expected`.

    Rzuca:
        ValueError: Gdy którakolwiek macierz nie ma kształtu `(BOARD_SIZE, BOARD_SIZE)`.
    """
    validate_state_matrix(observed, "observed")
    validate_state_matrix(expected, "expected")
    rows, cols = np.where(observed != expected)
    
    coords: list[tuple[int, int]] = []
    for row, col in zip(rows, cols):
        coords.append((int(row), int(col)))
    return coords


def compute_visual_cell_diff(
    prev_board_image: np.ndarray,
    curr_board_image: np.ndarray,
    margin_ratio: float = 0.0,
    vertical_shift_ratio: float = 0.0,
) -> np.ndarray:
    """Oblicza średnią różnicę bezwzględną pikseli dla każdego z 64 pól między dwoma obrazami planszy.

    Opcjonalna metryka wizualna uzupełniająca dyskretne porównanie `CellState`
    przy rozstrzyganiu niejednoznaczności ruchów lub drobnych zmian na polach.

    Argumenty:
        prev_board_image: Poprzedni wyprostowany obraz planszy (`H x W` lub `H x W x C`).
        curr_board_image: Bieżący wyprostowany obraz planszy o tym samym kształcie co `prev_board_image`.
        margin_ratio: Wewnętrzny margines odcinany z każdej strony pola z zakresu `[0.0, 0.5)`.
        vertical_shift_ratio: Przesunięcie pionowe w ułamkach wysokości pola (dla kamer pod kątem).

    Zwraca:
        Tablica `(BOARD_SIZE, BOARD_SIZE)` typu `float64` ze średnimi różnicami bezwzględnymi pikseli.

    Rzuca:
        ValueError: Gdy kształty obrazów się różnią, liczba wymiarów jest nieprawidłowa,
            `margin_ratio` jest poza `[0.0, 0.5)` lub obraz jest mniejszy niż `8x8`.
    """
    if prev_board_image.shape != curr_board_image.shape:
        raise ValueError(
            f"Obrazy planszy muszą mieć identyczny kształt, otrzymano "
            f"{prev_board_image.shape} oraz {curr_board_image.shape}"
        )
    if prev_board_image.ndim not in (2, 3):
        raise ValueError(
            f"Oczekiwano obrazu 2D lub 3D, otrzymano {prev_board_image.ndim}D"
        )
    if not (0.0 <= margin_ratio < 0.5):
        raise ValueError(
            f"Parametr `margin_ratio` musi należeć do [0.0, 0.5), otrzymano {margin_ratio}"
        )

    h, w = prev_board_image.shape[:2]
    if h < BOARD_SIZE or w < BOARD_SIZE:
        raise ValueError(
            f"Wymiary obrazu planszy ({h}, {w}) muszą wynosić co najmniej ({BOARD_SIZE}, {BOARD_SIZE})"
        )

    cell_h = h / BOARD_SIZE
    cell_w = w / BOARD_SIZE
    shift_y = vertical_shift_ratio * cell_h
    abs_diff = np.abs(
        curr_board_image.astype(np.float64) - prev_board_image.astype(np.float64)
    )

    scores = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float64)
    for row in range(BOARD_SIZE):
        y0 = int(round(row * cell_h + shift_y + cell_h * margin_ratio))
        y1 = int(round((row + 1) * cell_h + shift_y - cell_h * margin_ratio))
        y0 = max(0, min(h - 1, y0))
        y1 = max(y0 + 1, min(h, y1))

        for col in range(BOARD_SIZE):
            x0 = int(round(col * cell_w + cell_w * margin_ratio))
            x1 = int(round((col + 1) * cell_w - cell_w * margin_ratio))
            x0 = max(0, min(w - 1, x0))
            x1 = max(x0 + 1, min(w, x1))

            scores[row, col] = float(np.mean(abs_diff[y0:y1, x0:x1]))

    return scores
