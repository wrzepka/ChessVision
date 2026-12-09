"""Budowanie siatki 9x9 szachownicy z linii Hougha i przypisywanie nazw pól.

Hough zwykle znajduje tylko część z 18 linii szachownicy (część jest zasłonięta
przez bierki albo słabo widoczna). Dlatego dla każdej rodziny linii (pionowe,
poziome) dopasowujemy regularną "kratkę":

1. linie dzielimy na pionowe i poziome, a każdą opisujemy położeniem na osi
   przechodzącej przez środek obrazu i kątem,
2. szacujemy odstęp między liniami (okresowość położeń) i nadajemy każdej
   linii indeks całkowity k,
3. dopasowujemy położenie(k) i kąt(k) wielomianem, co pozwala odtworzyć
   brakujące linie (także przy lekkiej perspektywie),
4. spośród możliwych okien 9 kolejnych linii w każdej rodzinie wybieramy to,
   w którym pola najlepiej układają się w szachownicę (kontrast jasnych
   i ciemnych pól), a pola tuż za oknem - nie (tam powinna być ramka).
"""

import cv2
import numpy as np

from chess_tracker.pieces.board_state import BOARD_SIZE

N_LINES = BOARD_SIZE + 1

# --- dopasowanie kratki ---
MIN_CELL_FRACTION = 1 / 40     # min. rozmiar pola jako ułamek krótszego boku obrazu
MAX_CELL_FRACTION = 1 / 8      # max. rozmiar pola jako ułamek krótszego boku obrazu
MERGE_FRACTION = 0.3           # linie bliżej niż ten ułamek min. pola są scalane
SPACING_STEP = 0.25            # krok przeszukiwania odstępu [px]
SPACING_SCORE_RATIO = 0.85     # jak blisko maksimum musi być wynik okresowości
OUTLIER_FRACTION = 0.25        # max. odchyłka linii od kratki (ułamek pola)
MIN_LINES_PER_FAMILY = 3       # ile różnych linii w rodzinie potrzeba do dopasowania

# --- wybór okna 9 linii ---
SAMPLE_OFFSETS = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))  # miejsca próbek w polu
SAMPLE_RADIUS = 0.08           # promień próbki jasności (ułamek pola)
IMAGE_MARGIN = 2               # dopuszczalne wyjście siatki poza obraz [px]


def _split_families(lines) -> tuple[np.ndarray, np.ndarray]:
    """Dzieli linie na pionowe i poziome (po kącie).

    Przyjmuje: lines - linie (N, 2) rho, theta.
    Zwraca: (vertical, horizontal) - dwie tablice linii.
    """
    vertical, horizontal = [], []
    for line in lines:
        rho, theta = float(line[0]), float(line[1])
        if abs(np.cos(theta)) >= abs(np.sin(theta)):
            if theta > np.pi / 2:
                theta -= np.pi
                rho = -rho
            vertical.append((rho, theta))
        else:
            horizontal.append((rho, theta))
    return np.array(vertical).reshape(-1, 2), np.array(horizontal).reshape(-1, 2)


def _positions(family: np.ndarray, vertical: bool, center: tuple[float, float]) -> np.ndarray:
    """Liczy położenie każdej linii na osi przez środek obrazu.

    Przyjmuje: family - linie jednej rodziny, vertical - czy pionowe, center - (xc, yc).
    Zwraca: x przy y=yc (pionowe) albo y przy x=xc (poziome).
    """
    xc, yc = center
    rho, theta = family[:, 0], family[:, 1]
    if vertical:
        return (rho - yc * np.sin(theta)) / np.cos(theta)
    return (rho - xc * np.cos(theta)) / np.sin(theta)


def _to_rho(pos: np.ndarray, theta: np.ndarray, vertical: bool, center: tuple[float, float]) -> np.ndarray:
    """Zamienia położenie i kąt z powrotem na rho (odwrotność `_positions`).

    Przyjmuje: pos, theta - położenia i kąty, vertical - czy pionowe, center - (xc, yc).
    Zwraca: tablica rho.
    """
    xc, yc = center
    if vertical:
        return pos * np.cos(theta) + yc * np.sin(theta)
    return xc * np.cos(theta) + pos * np.sin(theta)


def _merge_close(pos: np.ndarray, theta: np.ndarray, min_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Scala linie leżące bliżej siebie niż min_gap (duplikaty z Hougha).

    Przyjmuje: pos, theta - położenia i kąty linii, min_gap - minimalny odstęp [px].
    Zwraca: (pos, theta) po scaleniu, posortowane.
    """
    order = np.argsort(pos)
    pos, theta = pos[order], theta[order]
    groups: list[list[int]] = [[0]]
    for i in range(1, len(pos)):
        if pos[i] - pos[groups[-1][-1]] < min_gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    merged_pos = np.array([pos[g].mean() for g in groups])
    merged_theta = np.array([theta[g].mean() for g in groups])
    return merged_pos, merged_theta


def _estimate_spacing(pos: np.ndarray, min_d: float, max_d: float) -> float:
    """Szacuje odstęp między liniami jako okres, do którego najlepiej pasują położenia.

    Przyjmuje: pos - położenia linii, min_d, max_d - zakres możliwych odstępów [px].
    Zwraca: odstęp [px] (największy okres z wynikiem bliskim maksimum, żeby nie wybrać d/2).
    """
    ds = np.arange(min_d, max_d, SPACING_STEP)
    phases = np.exp(2j * np.pi * pos[None, :] / ds[:, None])
    scores = np.abs(phases.mean(axis=1))
    best = scores.max()
    is_peak = np.r_[False, (scores[1:-1] >= scores[:-2]) & (scores[1:-1] >= scores[2:]), False]
    is_peak |= scores == best
    candidates = np.where(is_peak & (scores >= SPACING_SCORE_RATIO * best))[0]
    return float(ds[candidates.max()])


def _fit_lattice(pos: np.ndarray, theta: np.ndarray, min_d: float, max_d: float):
    """Dopasowuje regularną kratkę do linii jednej rodziny (położenie i kąt od numeru k).

    Przyjmuje: pos, theta - położenia i kąty linii, min_d, max_d - zakres odstępów.
    Zwraca: (pos_poly, theta_poly, k_min, k_max) albo None, gdy linii jest za mało.
    """
    if len(pos) < MIN_LINES_PER_FAMILY:
        return None
    pos, theta = _merge_close(pos, theta, MERGE_FRACTION * min_d)
    if len(pos) < MIN_LINES_PER_FAMILY:
        return None

    d = _estimate_spacing(pos, min_d, max_d)
    k = np.round((pos - pos[0]) / d).astype(int)

    inliers = np.ones(len(pos), dtype=bool)
    pos_poly = None
    for _ in range(2):  # dopasowanie + jedno odrzucenie odstających linii
        ks, ps = k[inliers], pos[inliers]
        if len(np.unique(ks)) < 2:
            return None
        degree = 2 if len(np.unique(ks)) >= 5 else 1
        pos_poly = np.poly1d(np.polyfit(ks, ps, degree))
        inliers = np.abs(pos_poly(k) - pos) < OUTLIER_FRACTION * d
        if inliers.sum() < MIN_LINES_PER_FAMILY:
            return None

    ks = k[inliers]
    theta_poly = np.poly1d(np.polyfit(ks, theta[inliers], 1))
    return pos_poly, theta_poly, int(ks.min()), int(ks.max())


def _lines_from_lattice(lattice, start: int, count: int, vertical: bool, center) -> np.ndarray:
    """Odtwarza linie o kolejnych numerach z dopasowanej kratki.

    Przyjmuje: lattice - wynik `_fit_lattice`, start - pierwszy numer, count - liczba linii,
        vertical - czy pionowe, center - (xc, yc).
    Zwraca: tablica (count, 2) linii rho, theta.
    """
    pos_poly, theta_poly, _, _ = lattice
    ks = np.arange(start, start + count)
    theta = theta_poly(ks)
    rho = _to_rho(pos_poly(ks), theta, vertical, center)
    return np.stack([rho, theta], axis=1)


def _intersect(horizontal: np.ndarray, vertical: np.ndarray) -> np.ndarray:
    """Liczy przecięcia każdej linii poziomej z każdą pionową.

    Przyjmuje: horizontal - linie (H, 2), vertical - linie (V, 2).
    Zwraca: tablica (H, V, 2) punktów (x, y).
    """
    r1, t1 = horizontal[:, 0:1], horizontal[:, 1:2]          # (H, 1)
    r2, t2 = vertical[None, :, 0], vertical[None, :, 1]      # (1, V)
    c1, s1, c2, s2 = np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)
    det = c1 * s2 - s1 * c2
    x = (r1 * s2 - s1 * r2) / det
    y = (c1 * r2 - r1 * c2) / det
    return np.stack([x, y], axis=-1).astype(np.float32)


def _window_starts(lattice) -> range:
    """Podaje możliwe początki okna 9 linii obejmującego wykryte linie (z zapasem 1).

    Przyjmuje: lattice - wynik `_fit_lattice`.
    Zwraca: range numerów pierwszej linii okna.
    """
    _, _, k_min, k_max = lattice
    lo, hi = min(k_min, k_max - BOARD_SIZE), max(k_min, k_max - BOARD_SIZE)
    return range(lo - 1, hi + 2)


def sample_cell_patches(
        integral: np.ndarray,
        points: np.ndarray,
        offsets,
        radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Liczy średnie małych łatek w wybranych miejscach każdego pola (z obrazu całkowego).

    Przyjmuje: integral - obraz całkowy (cv2.integral), points - siatka (N+1, M+1, 2),
        offsets - położenia (u, v) łatek w polu (0..1), radius - promień łatki (ułamek pola).
    Zwraca: (samples, valid) - średnie (K, N, M[, C]) i maska (N, M) pól mieszczących się w obrazie.
    """
    h, w = integral.shape[0] - 1, integral.shape[1] - 1
    tl, tr = points[:-1, :-1], points[:-1, 1:]                 # (N, M, 2)
    bl, br = points[1:, :-1], points[1:, 1:]
    size = np.linalg.norm(br - tl, axis=-1) / np.sqrt(2)
    rad = np.maximum(1, (size * radius).astype(int))            # (N, M)
    area = (2 * rad + 1) ** 2
    if integral.ndim == 3:
        area = area[..., None]

    samples, valid = [], np.ones(rad.shape, dtype=bool)
    for u, v in offsets:
        top = tl + (tr - tl) * u
        bottom = bl + (br - bl) * u
        xy = (top + (bottom - top) * v).astype(int)
        x, y = xy[..., 0], xy[..., 1]
        valid &= (x - rad >= 0) & (y - rad >= 0) & (x + rad < w) & (y + rad < h)
        x0, x1 = np.clip(x - rad, 0, w), np.clip(x + rad + 1, 0, w)
        y0, y1 = np.clip(y - rad, 0, h), np.clip(y + rad + 1, 0, h)
        total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        samples.append(total / area)
    return np.stack(samples), valid


def _cell_brightness(integral: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Liczy jasność pól jako medianę 4 łatek przy rogach (środek zasłaniają bierki).

    Przyjmuje: integral - obraz całkowy szarości, points - siatka (N+1, M+1, 2).
    Zwraca: tablica (N, M) jasności, NaN dla pól poza obrazem.
    """
    samples, valid = sample_cell_patches(integral, points, SAMPLE_OFFSETS, SAMPLE_RADIUS)
    out = np.median(samples, axis=0)
    out[~valid] = np.nan
    return out


def _signed_contrast(values: np.ndarray, parity: np.ndarray, reference: float) -> float:
    """Mierzy, jak mocno pola układają się w szachownicę (+ dla parzystych, - dla nieparzystych).

    Przyjmuje: values - jasności pól, parity - parzystość (r + c), reference - jasność odniesienia.
    Zwraca: średnia z (+/-)(jasność - reference) po polach widocznych w obrazie.
    """
    ok = ~np.isnan(values)
    if not ok.any():
        return 0.0
    signs = np.where(parity[ok] % 2 == 0, 1.0, -1.0)
    return float(np.mean(signs * (values[ok] - reference)))


def _checker_score(integral: np.ndarray, extended: np.ndarray) -> float:
    """Ocenia okno 8x8: kontrast szachownicy w środku minus kontrast tuż za oknem (ramka).

    Przyjmuje: integral - obraz całkowy szarości, extended - siatka (11, 11, 2) okna poszerzonego o 1 linię.
    Zwraca: wynik - im większy, tym lepiej okno pokrywa planszę.
    """
    values = _cell_brightness(integral, extended)      # (10, 10)
    inner = values[1:-1, 1:-1]
    if np.isnan(inner).any():
        return 0.0
    rr, cc = np.indices(values.shape)
    parity = rr + cc
    reference = float(np.median(inner))

    inside = _signed_contrast(inner, parity[1:-1, 1:-1], reference)
    sign = 1.0 if inside >= 0 else -1.0
    sides = [
        (values[0, 1:-1], parity[0, 1:-1]),
        (values[-1, 1:-1], parity[-1, 1:-1]),
        (values[1:-1, 0], parity[1:-1, 0]),
        (values[1:-1, -1], parity[1:-1, -1]),
    ]
    ring = max(max(0.0, sign * _signed_contrast(v, p, reference)) for v, p in sides)
    return abs(inside) - ring


def square_names(white_on_top: bool = False) -> np.ndarray:
    """Buduje macierz nazw pól w układzie obrazu.

    Przyjmuje: white_on_top - True, gdy białe są u góry obrazu (u góry 1. linia, kolumny h..a).
    Zwraca: tablica (8, 8) nazw, np. "e4".
    """
    names = np.empty((BOARD_SIZE, BOARD_SIZE), dtype="<U2")
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if white_on_top:
                file, rank = chr(ord("h") - c), r + 1
            else:
                file, rank = chr(ord("a") + c), BOARD_SIZE - r
            names[r, c] = f"{file}{rank}"
    return names


def cell_corners(grid: np.ndarray, row: int, col: int) -> np.ndarray:
    """Zwraca narożniki pola: lewy górny, prawy górny, prawy dolny, lewy dolny.

    Przyjmuje: grid - siatka (9, 9, 2), row, col - współrzędne pola.
    Zwraca: tablica (4, 2).
    """
    return np.array([
        grid[row, col],
        grid[row, col + 1],
        grid[row + 1, col + 1],
        grid[row + 1, col],
    ], dtype=np.float32)


def find_square(squares: np.ndarray, name: str) -> tuple[int, int]:
    """Szuka pola o podanej nazwie w macierzy nazw.

    Przyjmuje: squares - macierz nazw (8, 8), name - np. "e4".
    Zwraca: (row, col); ValueError, gdy pola nie ma.
    """
    rows, cols = np.where(squares == name)
    if len(rows) == 0:
        raise ValueError(f"Nieznane pole: {name}")
    return int(rows[0]), int(cols[0])


def board_mask(shape: tuple[int, ...], grid: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Tworzy maskę czworokąta planszy, opcjonalnie poszerzonego o margines.

    Przyjmuje: shape - kształt klatki, grid - siatka (9, 9, 2), margin - poszerzenie (ułamek planszy na stronę).
    Zwraca: maska (h, w) uint8, 255 = plansza.
    """
    h, w = shape[:2]
    corners = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]], dtype=np.float32)
    center = corners.mean(axis=0)
    expanded = center + (corners - center) * (1.0 + 2.0 * margin)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(expanded).astype(np.int32), 255)
    return mask


def warp_board(frame: np.ndarray, grid: np.ndarray, size: int = 400) -> np.ndarray:
    """Prostuje planszę do kwadratu (wejście dla modułu `pieces`).

    Przyjmuje: frame - klatka BGR, grid - siatka (9, 9, 2), size - bok wyniku [px].
    Zwraca: obraz size x size.
    """
    src = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]], dtype=np.float32)
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (size, size))


def detect_board_grid(
        gray: np.ndarray,
        lines,
        white_on_top: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Wyznacza siatkę szachownicy i nazwy pól z linii Hougha.

    Dopasowuje kratkę do linii pionowych i poziomych, a potem wybiera okno 9x9 linii
    o najlepszym `_checker_score`.

    Przyjmuje: gray - obraz w skali szarości, lines - linie (N, 2) rho, theta,
        white_on_top - orientacja planszy.
    Zwraca: (grid, squares) - punkty (9, 9, 2) i nazwy pól (8, 8) - albo None.
    """
    if len(lines) == 0:
        return None
    h, w = gray.shape[:2]
    center = (w / 2, h / 2)
    min_d = min(h, w) * MIN_CELL_FRACTION
    max_d = min(h, w) * MAX_CELL_FRACTION

    vertical, horizontal = _split_families(lines)
    lattices = {}
    for is_vertical, family in ((True, vertical), (False, horizontal)):
        if len(family) == 0:
            return None
        pos = _positions(family, is_vertical, center)
        lattice = _fit_lattice(pos, family[:, 1], min_d, max_d)
        if lattice is None:
            return None
        lattices[is_vertical] = lattice

    integral = cv2.integral(gray, sdepth=cv2.CV_64F)
    best_grid, best_score = None, 0.0
    for sv in _window_starts(lattices[True]):
        v_lines = _lines_from_lattice(lattices[True], sv - 1, N_LINES + 2, True, center)
        for sh in _window_starts(lattices[False]):
            h_lines = _lines_from_lattice(lattices[False], sh - 1, N_LINES + 2, False, center)
            extended = _intersect(h_lines, v_lines)
            grid = extended[1:-1, 1:-1]
            xs, ys = grid[..., 0], grid[..., 1]
            if (xs.min() < -IMAGE_MARGIN or ys.min() < -IMAGE_MARGIN
                    or xs.max() > w + IMAGE_MARGIN or ys.max() > h + IMAGE_MARGIN):
                continue
            score = _checker_score(integral, extended)
            if score > best_score:
                best_grid, best_score = np.ascontiguousarray(grid), score

    if best_grid is None:
        return None
    return best_grid, square_names(white_on_top)
