"""Śledzenie planszy klatka po klatce: siatka pól + stabilność (widoczność pól).

Detekcja siatki jest kosztowna, więc liczymy ją tylko co DETECT_EVERY klatek,
a w klatkach pomiędzy używamy ostatniej siatki. Widoczność pól (tania)
sprawdzamy na każdej klatce.

Obszar poszukiwań nie jest stały - wyznacza go siatka z poprzedniej detekcji
(poszerzona o SEARCH_MARGIN). Na początku nagrania i po MAX_MISSED nieudanych
detekcjach z rzędu szukamy na całej klatce.
"""

from dataclasses import dataclass

import numpy as np

from chess_tracker.board.detector import find_board_lines
from chess_tracker.board.grid import board_mask, detect_board_grid
from chess_tracker.board.stability import square_visibility

SEARCH_MARGIN = 0.15          # obszar szukania linii: plansza z poprzedniej klatki + margines
MAX_MISSED = 5                # po tylu nieudanych detekcjach wracamy do szukania na całej klatce
DETECT_EVERY = 3              # siatkę wykrywamy co tyle klatek


@dataclass
class BoardFrame:
    """Wynik śledzenia dla jednej klatki."""
    grid: np.ndarray | None           # (9, 9, 2) ostatnio wykryta siatka albo None
    squares: np.ndarray | None        # (8, 8) nazwy pól albo None
    stable: bool                      # czy klatka jest stabilna (widać wszystkie pola)
    visible: np.ndarray | None        # (8, 8) bool - które pola są widoczne; None bez siatki


class BoardTracker:
    """Użycie:
        tracker = BoardTracker(white_on_top=True)
        for frame in video:
            result = tracker.process(frame)
    """

    def __init__(self, white_on_top: bool = False, detect_every: int = DETECT_EVERY) -> None:
        """Ustawia stan początkowy trackera.

        Przyjmuje: white_on_top - orientacja planszy, detect_every - co ile klatek wykrywać siatkę.
        """
        self.white_on_top = white_on_top
        self.detect_every = max(1, detect_every)
        self.last_grid: np.ndarray | None = None
        self.last_squares: np.ndarray | None = None
        self.grid_found = False       # czy ostatnia detekcja znalazła siatkę
        self.missed = 0
        self._frame_count = 0

    def process(self, frame: np.ndarray) -> BoardFrame:
        """Przetwarza klatkę: co detect_every klatek wykrywa siatkę, zawsze sprawdza widoczność pól.

        Przyjmuje: frame - klatka BGR.
        Zwraca: BoardFrame (siatka, nazwy pól, stabilność, widoczność pól).
        """
        if self._frame_count % self.detect_every == 0:
            self._detect(frame)
        self._frame_count += 1

        visible = square_visibility(frame, self.last_grid) if self.grid_found else None
        stable = visible is not None and bool(visible.all())
        return BoardFrame(self.last_grid, self.last_squares, stable, visible)

    def _detect(self, frame: np.ndarray) -> None:
        """Wykrywa siatkę w obszarze poprzedniej (albo na całej klatce) i zapamiętuje wynik.

        Przyjmuje: frame - klatka BGR.
        Zwraca: nic; przy porażce zostaje poprzednia siatka i rośnie licznik porażek.
        """
        search_mask = None
        if self.last_grid is not None and self.missed < MAX_MISSED:
            search_mask = board_mask(frame.shape, self.last_grid, SEARCH_MARGIN)

        gray, lines = find_board_lines(frame, search_mask)
        result = detect_board_grid(gray, lines, white_on_top=self.white_on_top)
        self.grid_found = result is not None
        if result is not None:
            self.last_grid, self.last_squares = result
            self.missed = 0
        else:
            self.missed += 1
