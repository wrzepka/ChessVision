"""Wykrywanie linii szachownicy: preprocessing, narożniki Shi-Tomasi, transformata Hougha."""

import cv2
import numpy as np

# --- wstępne przetwarzanie ---
BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150

# --- narożniki (Shi-Tomasi) ---
MAX_CORNERS = 100
CORNER_QUALITY = 0.01
CORNER_MIN_DISTANCE = 10

# --- transformata Hougha ---
HOUGH_RHO = 1                 # rozdzielczość odległości [px]
HOUGH_THETA = np.pi / 180     # rozdzielczość kąta [rad]
HOUGH_THRESHOLD = 100         # min. liczba głosów w akumulatorze

# --- filtr linii ---
MIN_CORNERS = 3               # ile narożników musi leżeć na linii
TOL = 4                       # max odległość narożnika od linii [px]


def preprocess(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zamienia klatkę na szarość, rozmywa ją i wykrywa krawędzie (Canny).

    Przyjmuje: frame - klatka BGR.
    Zwraca: (gray, edges) - obraz w skali szarości i mapa krawędzi.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    return gray, edges


def detect_corners(gray: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Wykrywa narożniki metodą Shi-Tomasi (głównie skrzyżowania pól).

    Przyjmuje: gray - obraz w skali szarości, mask - opcjonalny obszar poszukiwań.
    Zwraca: tablica (N, 2) z punktami (x, y).
    """
    corners = cv2.goodFeaturesToTrack(gray, MAX_CORNERS, CORNER_QUALITY,
                                      CORNER_MIN_DISTANCE, mask=mask)
    return corners.reshape(-1, 2) if corners is not None else np.empty((0, 2))


def detect_lines(edges: np.ndarray) -> np.ndarray:
    """Wykrywa proste transformatą Hougha.

    Przyjmuje: edges - mapa krawędzi.
    Zwraca: tablica (N, 2) z liniami (rho, theta).
    """
    lines = cv2.HoughLines(edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESHOLD)
    return lines[:, 0] if lines is not None else np.empty((0, 2))


def filter_lines_by_corners(lines: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Zostawia linie, na których leży co najmniej MIN_CORNERS narożników.

    Przyjmuje: lines - linie (N, 2), corners - narożniki (M, 2).
    Zwraca: przefiltrowane linie (K, 2).
    """
    if len(corners) == 0 or len(lines) == 0:
        return np.empty((0, 2))
    xs, ys = corners[:, 0], corners[:, 1]
    rho, theta = lines[:, 0:1], lines[:, 1:2]
    dist = np.abs(xs * np.cos(theta) + ys * np.sin(theta) - rho)   # (linie, narożniki)
    return lines[(dist < TOL).sum(axis=1) >= MIN_CORNERS]


def find_board_lines(frame: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cały etap detekcji linii: preprocessing, narożniki, Hough i filtr.

    Przyjmuje: frame - klatka BGR, mask - opcjonalny obszar poszukiwań (255 = szukaj).
    Zwraca: (gray, lines) - obraz w skali szarości i linie (N, 2) rho, theta.
    """
    gray, edges = preprocess(frame)
    if mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=mask)
    corners = detect_corners(gray, mask)
    lines = detect_lines(edges)
    return gray, filter_lines_by_corners(lines, corners)
