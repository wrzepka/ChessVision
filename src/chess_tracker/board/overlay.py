"""Rysowanie wyników śledzenia planszy na klatce (wszystkie funkcje rysują na miejscu)."""

import cv2
import numpy as np

from chess_tracker.board.grid import cell_corners

GRID_COLOR = (0, 255, 255)    # BGR
LABEL_COLOR = (255, 0, 255)
STABLE_COLOR = (0, 200, 0)
UNSTABLE_COLOR = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_grid(frame: np.ndarray, grid: np.ndarray, squares: np.ndarray | None = None) -> None:
    """Rysuje siatkę 9x9 i (opcjonalnie) nazwy pól.

    Przyjmuje: frame - obraz (rysuje na nim), grid - siatka (9, 9, 2), squares - nazwy pól albo None.
    """
    pts = np.round(grid).astype(np.int32)
    for i in range(pts.shape[0]):
        cv2.polylines(frame, [np.ascontiguousarray(pts[i, :])], False, GRID_COLOR, 1)
        cv2.polylines(frame, [np.ascontiguousarray(pts[:, i])], False, GRID_COLOR, 1)

    if squares is not None:
        for r in range(squares.shape[0]):
            for c in range(squares.shape[1]):
                x, y = cell_corners(grid, r, c)[0] + 3
                cv2.putText(frame, str(squares[r, c]), (int(x), int(y) + 9), FONT, 0.3, LABEL_COLOR, 1)


def draw_hidden_squares(frame: np.ndarray, grid: np.ndarray, visible: np.ndarray) -> None:
    """Zamalowuje półprzezroczyście na czerwono pola uznane za zasłonięte.

    Przyjmuje: frame - obraz (rysuje na nim), grid - siatka (9, 9, 2), visible - widoczność (8, 8).
    """
    if visible.all():
        return
    layer = frame.copy()
    for r, c in zip(*np.where(~visible)):
        cv2.fillConvexPoly(layer, np.round(cell_corners(grid, r, c)).astype(np.int32), UNSTABLE_COLOR)
    cv2.addWeighted(layer, 0.4, frame, 0.6, 0, dst=frame)


def draw_stability(frame: np.ndarray, stable: bool, visible: np.ndarray | None = None) -> None:
    """Pisze w prawym górnym rogu STABILNA/NIESTABILNA i liczbę widocznych pól.

    Przyjmuje: frame - obraz (rysuje na nim), stable - czy stabilna, visible - widoczność (8, 8) albo None.
    """
    text = "STABILNA" if stable else "NIESTABILNA"
    color = STABLE_COLOR if stable else UNSTABLE_COLOR
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    w = frame.shape[1]
    x0, y0 = w - tw - 16, 8
    cv2.rectangle(frame, (x0, y0), (w - 6, y0 + th + 12), (0, 0, 0), -1)
    cv2.putText(frame, text, (x0 + 5, y0 + th + 5), FONT, 0.6, color, 2)
    info = "brak siatki" if visible is None else f"widoczne pola: {int(visible.sum())}/{visible.size}"
    cv2.putText(frame, info, (x0 - 30, y0 + th + 28), FONT, 0.45, color, 1)
