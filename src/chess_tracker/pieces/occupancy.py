from warnings import deprecated

import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.const import CellState, CellColor, BOARD_SIZE, DEFAULT_CENTER_RATIO, \
    DEFAULT_VERTICAL_SHIFT_RATIO, DEFAULT_MARGIN_RATIO, EMPTY_HIGH_PERCENTILE, OCCUPANCY_LOW_PERCENTILE, \
    DEFAULT_OCC_FALLBACK_THRESHOLD, DEFAULT_OCC_DISTANCE_PERCENTILE


@deprecated("CANNY + 'Lab' combination is not currently used")
def compute_occupancy_ratio(
        cell_background: np.ndarray,
        blur_ksize: tuple[int, int] = (5, 5),
        canny_low: int = 80,
        canny_high: int = 200
) -> float:
    """
    Oblicza wskaźnik zajętości pola szachownicy na podstawie gęstości krawędzi oraz zmienności jasności obrazu.

    Args:
        cell_background: Wycięty obraz pojedynczego pola w formacie BGR.
        blur_ksize: Rozmiar jądra `(szerokość, wysokość)` dla rozmycia Gaussa.
        canny_low: Dolny próg histerezy dla detektora krawędzi Canny'ego.
        canny_high: Górny próg histerezy dla detektora krawędzi Canny'ego.

    Returns:
        Wynik liczbowy określający prawdopodobieństwo zajętości pola
        (suma udziału pikseli krawędzi oraz połowy znormalizowanego odchylenia
        standardowego kanału jasności L z przestrzeni LAB) lub `0.0`, jeśli
        wycinek jest pusty.
    """
    if cell_background.size == 0:
        return 0.0

    gray = cv2.cvtColor(cell_background, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, blur_ksize, 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    edges_ratio = cv2.countNonZero(edges) / float(edges.size)
    # return cv2.countNonZero(edges) / float(edges.size)

    lab = cv2.cvtColor(cell_background, cv2.COLOR_BGR2LAB)
    l_std = np.std(lab[:, :, 0]) / 255.0
    return edges_ratio + l_std * 0.5


def compute_cell_lab(cell_crop: np.ndarray, center_ratio: float = DEFAULT_CENTER_RATIO) -> np.ndarray:
    """
    Oblicza medianę wektora `[L, a, b]` ze środkowego obszaru pola.

    Wycina centralny fragment obrazu pola na podstawie podanego współczynnika, konwertuje go z przestrzeni BGR do LAB,
    a następnie wyznacza medianę wartości dla każdego z trzech kanałów.

    Args:
        cell_crop: Wycięty obraz pojedynczego pola w formacie BGR.
        center_ratio: Ułamek szerokości i wysokości pola zachowywany wokół jego środka, z zakresu `(0.0, 1.0]`.

    Returns:
        Jednowymiarowa tablica `np.ndarray` o kształcie `(3,)` i typie `float`, zawierająca mediany kanałów `[L, a, b]`.
    """
    h, w = cell_crop.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    center = cell_crop[pad_y:max(1, h - pad_y), pad_x:max(1, w - pad_x)]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(float)
    return np.median(lab.reshape(-1, 3), axis=0)


def compute_cell_distance(
        cell_crop: np.ndarray,
        reference_lab: np.ndarray,
        center_ratio: float = DEFAULT_CENTER_RATIO,
        percentile: float = DEFAULT_OCC_DISTANCE_PERCENTILE,
) -> float:
    """
    Oblicza N-ty percentyl odległości `[L, a, b]` pikseli od wzorca pustego pola.

    Wycina centralny obszar pola, konwertuje go z przestrzeni BGR do LAB, a następnie wyznacza odległość euklidesową
    każdego piksela od wektora referencyjnego i zwraca wskazany percentyl tych odległości.

    Args:
        cell_crop: Wycięty obraz pojedynczego pola w formacie BGR.
        reference_lab: Referencyjny wektor koloru `[L, a, b]` pustego pola tej samej barwy, o kształcie `(3,)`.
        center_ratio: Ułamek szerokości i wysokości pola zachowywany wokół jego środka, z zakresu `(0.0, 1.0]`.
        percentile: Percentyl z zakresu `[0.0, 100.0]` stosowany do obliczonych odległości pikseli w przestrzeni LAB.

    Returns:
        Obliczona wartość N-tego percentyla odległości w przestrzeni LAB jako `float`.
    """
    h, w = cell_crop.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    center = cell_crop[pad_y:max(1, h - pad_y), pad_x:max(1, w - pad_x)]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(float)
    pixel_dists = np.linalg.norm(lab - reference_lab, axis=2)
    return float(np.percentile(pixel_dists, percentile))


def compute_empty_references(
        crops: dict[tuple[int, int], np.ndarray],
        expected_board: np.ndarray,
        center_ratio: float = DEFAULT_CENTER_RATIO,
) -> dict[CellColor, np.ndarray]:
    """
    Oblicza referencyjne wektory koloru `[L, a, b]` dla pustych jasnych i ciemnych pól.

    Na podstawie oczekiwanego stanu szachownicy wybiera puste pola, wyznacza dla każdego z nich medianę koloru w
    przestrzeni LAB, a następnie agreguje wyniki osobno dla pól jasnych i ciemnych, obliczając ich zbiorczą medianę.

    Args:
        crops: Słownik mapujący współrzędne `(wiersz, kolumna)` na wycięte obrazy poszczególnych pól w formacie BGR.
        expected_board: Tablica o wymiarach `BOARD_SIZE x BOARD_SIZE` zawierająca oczekiwane wartości `CellState`,
            wskazujące które pola są puste.
        center_ratio: Ułamek szerokości i wysokości każdego pola zachowywany wokół jego środka podczas obliczania
            koloru LAB, z zakresu `(0.0, 1.0]`.

    Returns:
        Słownik mapujący każdy kolor pola `CellColor` (`LIGHT`, `DARK`), dla którego znaleziono co najmniej jedną pustą
        próbkę, na odpowiadający mu referencyjny wektor `[L, a, b]` jako tablicę `np.ndarray` o kształcie `(3,)`
        i typie `float`.
    """
    empty_labs: dict[CellColor, list[np.ndarray]] = {color: [] for color in CellColor}

    for (row, col), crop in crops.items():
        if expected_board[row, col] == CellState.EMPTY:
            cell_color = CellColor.get_color_based_on_cell(row, col)
            empty_labs[cell_color].append(compute_cell_lab(crop, center_ratio=center_ratio))

    result = {}
    for color, labs in empty_labs.items():
        if labs:
            result[color] = np.median(np.stack(labs, axis=0), axis=0)
    return result


def extract_board_crops(
        board: np.ndarray,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
) -> dict[tuple[int, int], np.ndarray]:
    """
    Wycina wszystkie pola szachownicy do słownika współrzędnych i obrazów.

    Iteruje po wszystkich wierszach i kolumnach szachownicy o rozmiarze `BOARD_SIZE x BOARD_SIZE`, wycinając pojedyncze
    pola z uwzględnieniem zadanych marginesów i przesunięcia pionowego.

    Args:
        board: Obraz całej wyprostowanej szachownicy w formacie BGR.
        margin_ratio: Współczynnik marginesu przycinanego z każdej strony pojedynczego pola.
        vertical_shift_ratio: Współczynnik pionowego przesunięcia okna wycinania względem środka pola.

    Returns:
        Słownik mapujący współrzędne `(wiersz, kolumna)` na wycięte obrazy poszczególnych pól jako tablice `np.ndarray`.
    """
    crops: dict[tuple[int, int], np.ndarray] = {}
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crops[(row, col)] = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
    return crops


def compute_threshold_map(
        crops: dict[tuple[int, int], np.ndarray],
        expected_board: np.ndarray,
        empty_reference: dict[CellColor, np.ndarray],
        center_ratio: float = DEFAULT_CENTER_RATIO,
        fallback_thresh: float = DEFAULT_OCC_FALLBACK_THRESHOLD,
) -> np.ndarray:
    """
    Oblicza mapę progów decyzyjnych dla klasyfikacji zajętości pól szachownicy.

    Dla każdego pola oblicza odległość w przestrzeni LAB od wzorca pustego pola odpowiedniej barwy, a następnie
    rozdziela wyniki na pola puste i zajęte zgodnie z `expected_board`. Próg dla każdego koloru (`LIGHT`, `DARK`)
    wyznaczany jest jako średnia z górnego percentyla wyników pól pustych oraz dolnego percentyla wyników pól zajętych
    (lub przyjmuje wartość `fallback_thresh`, gdy brakuje próbek).

    Args:
        crops: Słownik mapujący współrzędne `(wiersz, kolumna)` na wycięte obrazy poszczególnych pól w formacie BGR.
        expected_board: Tablica o wymiarach `BOARD_SIZE x BOARD_SIZE` zawierająca oczekiwane wartości `CellState`,
            rozróżniające pola puste od zajętych.
        empty_reference: Słownik mapujący kolor pola `CellColor` na referencyjny wektor koloru `[L, a, b]`
            pustego pola o kształcie `(3,)`.
        center_ratio: Ułamek szerokości i wysokości pola zachowywany wokół jego środka podczas obliczania odległości
            LAB, z zakresu `(0.0, 1.0]`.
        fallback_thresh: Domyślny próg zastępczy stosowany dla danego koloru pola, gdy brakuje próbek pól pustych
            lub zajętych.

    Returns:
        Dwuwymiarowa tablica `np.ndarray` o kształcie `(BOARD_SIZE, BOARD_SIZE)` i typie `float`, zawierająca próg
        decyzyjny przypisany do każdego pola.
    """
    empty_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}
    occupancy_scores: dict[CellColor, list[float]] = {color: [] for color in CellColor}

    for (row, col), crop in crops.items():
        cell_color = CellColor.get_color_based_on_cell(row, col)
        if cell_color not in empty_reference:
            continue
        score = compute_cell_distance(crop, empty_reference[cell_color], center_ratio=center_ratio)
        if expected_board[row, col] == CellState.EMPTY:
            empty_scores[cell_color].append(score)
        else:
            occupancy_scores[cell_color].append(score)

    thresh_by_color: dict[CellColor, float] = {}
    for color in CellColor:
        if empty_scores[color] and occupancy_scores[color]:
            empty_high = float(np.percentile(empty_scores[color], EMPTY_HIGH_PERCENTILE))
            occ_low = float(np.percentile(occupancy_scores[color], OCCUPANCY_LOW_PERCENTILE))
            thresh_by_color[color] = 0.5 * (empty_high + occ_low)
        else:
            thresh_by_color[color] = fallback_thresh

    thresholds_map = np.empty((BOARD_SIZE, BOARD_SIZE), dtype=float)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            thresholds_map[row, col] = thresh_by_color[CellColor.get_color_based_on_cell(row, col)]
    return thresholds_map


# TODO: local/adaptive thresholding in future (probably)!
def calibrate_occupancy_threshold(
        board: np.ndarray,
        expected_board: np.ndarray | None = None,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
        center_ratio: float = DEFAULT_CENTER_RATIO,
        fallback_thresh: float = DEFAULT_OCC_FALLBACK_THRESHOLD,
) -> dict[str, object]:
    """
    Kalibruje mapę progów zajętości oraz referencyjne kolory pustych pól szachownicy.

    Wycina wszystkie pola szachownicy, wyznacza wzorcowe wektory kolorów `[L, a, b]` dla pustych pól jasnych i ciemnych
    na podstawie oczekiwanego układu figur, a następnie oblicza mapę progów decyzyjnych do klasyfikacji zajętości
    każdego pola.

    Args:
        board: Obraz całej wyprostowanej szachownicy w formacie BGR.
        expected_board: Opcjonalna tablica o wymiarach `BOARD_SIZE x BOARD_SIZE` zawierająca oczekiwane stany pól
            `CellState`. Jeśli `None`, używane jest standardowe ustawienie początkowe z `standard_initial_board()`.
        margin_ratio: Współczynnik marginesu przycinanego z każdej strony pojedynczego pola podczas wycinania.
        vertical_shift_ratio: Współczynnik pionowego przesunięcia okna wycinania względem środka pola.
        center_ratio: Ułamek szerokości i wysokości każdego pola zachowywany wokół jego środka podczas obliczania
            kolorów LAB, z zakresu `(0.0, 1.0]`.
        fallback_thresh: Domyślny próg zastępczy przekazywany do obliczeń mapy progów w przypadku braku wystarczającej
            liczby próbek pól pustych lub zajętych.

    Returns:
        Słownik z kluczami `"thresholds"` (tablica `np.ndarray` o kształcie `(BOARD_SIZE, BOARD_SIZE)` i typie `float`
        z progami zajętości) oraz `"empty_reference"` (słownik mapujący `CellColor` na referencyjny wektor`[L, a, b]`
        pustego pola jako `np.ndarray` o kształcie `(3,)`).
    """
    expected_board = expected_board if expected_board is not None else standard_initial_board()
    crops = extract_board_crops(board, margin_ratio, vertical_shift_ratio)
    empty_reference = compute_empty_references(crops, expected_board, center_ratio=center_ratio)
    thresholds_map = compute_threshold_map(
        crops,
        expected_board,
        empty_reference,
        center_ratio=center_ratio,
        fallback_thresh=fallback_thresh,
    )
    return {
        "thresholds": thresholds_map,
        "empty_reference": empty_reference,
    }


def detect_occupancy(
        board: np.ndarray,
        thresholds: dict[str, object],
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
        center_ratio: float = DEFAULT_CENTER_RATIO,
) -> np.ndarray:
    """
    Wykrywa zajęte pola na obrazie szachownicy przy użyciu skalibrowanych progów LAB.

    Wycina wszystkie pola szachownicy, oblicza dla każdego z nich odległość w przestrzeni LAB od wzorca pustego pola
    odpowiadającej barwy, a następnie porównuje wynik z mapą progów kalibracyjnych, aby określić, czy na polu stoi
    figura.

    Args:
        board: Wyprostowany obraz całej szachownicy w formacie BGR.
        thresholds: Słownik kalibracyjny zawierający klucz `"occupancy"` zmapowany na słownik zwrócony przez
            `calibrate_occupancy_threshold` (posiadający klucze `"thresholds"` oraz `"empty_reference"`).
        margin_ratio: Współczynnik marginesu przycinanego z krawędzi pojedynczego pola w funkcji `extract_cell_crop`.
        vertical_shift_ratio: Współczynnik pionowego przesunięcia okna wycinania stosowany w funkcji `extract_cell_crop`.
        center_ratio: Ułamek szerokości i wysokości każdego pola zachowywany wokół jego środka podczas obliczania
            odległości LAB, z zakresu `(0.0, 1.0]`.

    Returns:
        Tablica boolowska `np.ndarray` o wymiarach `BOARD_SIZE x BOARD_SIZE`, w której `True` oznacza pole zajęte,
        a `False` oznacza pole puste.
    """
    occupancy_dict = thresholds["occupancy"]
    threshold_map = occupancy_dict["thresholds"]
    empty_reference = occupancy_dict["empty_reference"]

    crops = extract_board_crops(board, margin_ratio, vertical_shift_ratio)

    occupied = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            cell_color = CellColor.get_color_based_on_cell(row, col)
            ref = empty_reference.get(cell_color)
            if ref is None:
                continue
            distance = compute_cell_distance(crops[(row, col)], ref, center_ratio=center_ratio)
            occupied[row, col] = distance > threshold_map[row, col]

    return occupied
