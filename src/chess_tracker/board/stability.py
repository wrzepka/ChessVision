"""Stabilność klatki = widoczność wszystkich pól szachownicy.

Bierki stoją na środkach pól, więc rogi pól prawie zawsze pokazują sam kolor
pola - i to niezależnie od tego, jak zmienia się pozycja w trakcie partii.
Ręka nad planszą zasłania całe pola razem z ich rogami.

Dla każdego pola próbkujemy 4 małe łatki przy rogach (kolor w przestrzeni Lab).
Wzorcowy kolor pól jasnych i ciemnych to mediana wszystkich próbek danej klasy
na bieżącej klatce (mediana jest odporna na zasłonięcie części pól, a liczenie
jej na bieżąco uodparnia na zmiany oświetlenia). Pole jest widoczne, jeśli
co najmniej MIN_MATCHING_CORNERS rogów ma kolor bliski wzorcowi swojej klasy
(pojedyncza bierka może zachodzić na róg czy dwa, ręka zasłania wszystkie).

Klatka jest stabilna, gdy widać wszystkie pola.
"""

import cv2
import numpy as np

from chess_tracker.board.grid import sample_cell_patches

CORNER_OFFSET = 0.12          # odległość próbki od rogu pola (ułamek pola)
SAMPLE_RADIUS = 0.06          # promień próbki (ułamek pola)
COLOR_TOLERANCE = 35.0        # max. odległość koloru (Lab) od wzorca klasy pola
MIN_MATCHING_CORNERS = 2      # ile rogów (z 4) musi pasować, żeby pole było widoczne

_CORNERS = (
    (CORNER_OFFSET, CORNER_OFFSET),
    (1 - CORNER_OFFSET, CORNER_OFFSET),
    (CORNER_OFFSET, 1 - CORNER_OFFSET),
    (1 - CORNER_OFFSET, 1 - CORNER_OFFSET),
)


def square_visibility(frame: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Sprawdza, które pola są widoczne (niezasłonięte np. ręką).

    Porównuje kolor łatek przy rogach pola z wzorcowym kolorem pól jasnych/ciemnych
    (mediana z bieżącej klatki); pole jest widoczne, gdy pasuje min. MIN_MATCHING_CORNERS rogów.

    Przyjmuje: frame - klatka BGR, grid - siatka (9, 9, 2).
    Zwraca: tablica (8, 8) bool, True = pole widoczne.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2LAB)
    integral = cv2.integral(lab, sdepth=cv2.CV_64F)
    samples, valid = sample_cell_patches(integral, grid, _CORNERS, SAMPLE_RADIUS)  # (4, 8, 8, 3)

    rows, cols = valid.shape
    parity = np.indices((rows, cols)).sum(axis=0) % 2
    matching = np.zeros((rows, cols), dtype=int)
    for p in (0, 1):
        cls = (parity == p) & valid
        if not cls.any():
            continue
        reference = np.median(samples[:, cls].reshape(-1, 3), axis=0)
        dist = np.linalg.norm(samples[:, cls] - reference, axis=-1)          # (4, n)
        matching[cls] = (dist < COLOR_TOLERANCE).sum(axis=0)

    return valid & (matching >= MIN_MATCHING_CORNERS)
