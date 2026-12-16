import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.const import (
    BOARD_SIZE,
    CellColor,
    CellState,
    DEFAULT_CENTER_RATIO,
    DEFAULT_COLOR_FALLBACK_THRESHOLD,
    DEFAULT_MARGIN_RATIO,
    DEFAULT_VERTICAL_SHIFT_RATIO,
)


def compute_piece_brightness(
    cell_background: np.ndarray,
    reference_lab: np.ndarray | None = None,
    center_ratio: float = DEFAULT_CENTER_RATIO,
    fg_percentile: float = 90.0,
) -> float:
    """
    Oblicza medianę jasności percepcyjnej (kanał L w przestrzeni LAB) wycinka pola.

    Wycina centralny fragment obrazu pola na podstawie podanego współczynnika i konwertuje go z przestrzeni BGR do LAB.
    Gdy przekazano `reference_lab`, jasność obliczana jest wyłącznie dla pikseli pierwszego planu najbardziej oddalonych
    euklidesowo od referencyjnego koloru pustego pola (powyżej zadanego percentyla).

    Args:
        cell_background: Wycięty obraz pojedynczego pola w formacie BGR.
        reference_lab: Opcjonalny referencyjny wektor koloru `[L, a, b]` pustego pola tej samej barwy, o kształcie `(3,)`.
        center_ratio: Ułamek szerokości i wysokości pola zachowywany wokół jego środka, z zakresu `(0.0, 1.0]`.
        fg_percentile: Percentyl z zakresu `[0.0, 100.0]` wyznaczający próg odległości kolorów dla wyodrębnienia pikseli
            pierwszego planu (bierki).

    Returns:
        Mediana jasności (kanał L) wybranego obszaru jako `float` lub `0.0`, jeśli wycinek jest pusty.
    """
    if cell_background.size == 0:
        return 0.0

    h, w = cell_background.shape[:2]
    pad_y = int(round(h * (1.0 - center_ratio) * 0.5))
    pad_x = int(round(w * (1.0 - center_ratio) * 0.5))
    cy0, cy1 = max(0, pad_y), max(1, h - pad_y)
    cx0, cx1 = max(0, pad_x), max(1, w - pad_x)

    center = cell_background[cy0:cy1, cx0:cx1]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(float)
    l_channel = lab[:, :, 0]

    if reference_lab is not None:
        dists = np.linalg.norm(lab - reference_lab.astype(float), axis=2)
        mask = dists >= np.percentile(dists, fg_percentile)
        return float(np.median(l_channel[mask]))

    return float(np.median(l_channel))

#TODO: TRY OUT OTSU THRESHOLDING!
def calibrate_color_threshold(
    board: np.ndarray,
    expected_board: np.ndarray | None = None,
    empty_reference: dict[CellColor, np.ndarray] | None = None,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
    center_ratio: float = DEFAULT_CENTER_RATIO,
    fallback_thresh: float = DEFAULT_COLOR_FALLBACK_THRESHOLD,
) -> float:
    """
    Kalibruje próg jasności oddzielający białe i czarne bierki.

    Analizuje pola zajęte przez bierki zgodnie z oczekiwanym stanem szachownicy, wyznaczając dla nich jasność w
    przestrzeni LAB. Próg decyzyjny obliczany jest jako średnia arytmetyczna z median jasności uzyskanych dla bierek
    białych oraz czarnych.

     Args:
        board: Obraz całej wyprostowanej szachownicy w formacie BGR.
        expected_board: Opcjonalna tablica o wymiarach `BOARD_SIZE x BOARD_SIZE` zawierająca oczekiwane stany pól
            `CellState`. Jeśli `None`, używane jest standardowe ustawienie początkowe z `standard_initial_board()`.
        empty_reference: Opcjonalny słownik mapujący kolor pola `CellColor` na referencyjny wektor koloru `[L, a, b]`
            pustego pola o kształcie `(3,)`.
        margin_ratio: Współczynnik marginesu przycinanego z każdej strony pojedynczego pola podczas wycinania.
        vertical_shift_ratio: Współczynnik pionowego przesunięcia okna wycinania względem środka pola.
        center_ratio: Ułamek szerokości i wysokości każdego pola zachowywany wokół jego środka podczas obliczania
            jasności, z zakresu `(0.0, 1.0]`.
        fallback_thresh: Domyślny próg zastępczy zwracany w przypadku braku wystarczającej liczby próbek białych
            lub czarnych bierek do przeprowadzenia kalibracji.

    Returns:
        Skalibrowany próg jasności (kanał L) jako `float`.
    """
    if expected_board is None:
        expected_board = standard_initial_board()

    white_scores: list[float] = []
    black_scores: list[float] = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            state = expected_board[row, col]
            if state not in (CellState.WHITE, CellState.BLACK):
                continue

            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            cell_empty_reference = None
            if empty_reference is not None:
                cell_color = CellColor.get_color_based_on_cell(row, col)
                cell_empty_reference = empty_reference.get(cell_color)

            brightness = compute_piece_brightness(
                crop,
                reference_lab=cell_empty_reference,
                center_ratio=center_ratio,
            )

            if state == CellState.WHITE:
                white_scores.append(brightness)
            elif state == CellState.BLACK:
                black_scores.append(brightness)

    if white_scores and black_scores:
        return 0.5 * (float(np.median(white_scores)) + float(np.median(black_scores)))
    return fallback_thresh


def classify_piece_color(
    cell_background: np.ndarray,
    thresholds: dict[str, float],
    reference_lab: np.ndarray | None = None,
    center_ratio: float = DEFAULT_CENTER_RATIO,
) -> CellState:
    """
    Klasyfikuje kolor bierki na pojedynczym polu jako biały lub czarny na podstawie jasności.

    Args:
        cell_background: Wycięty obraz pojedynczego pola w formacie BGR.
        thresholds: Słownik kalibracyjny zawierający klucz `"color"` zmapowany na liczbowy próg jasności.
        reference_lab: Opcjonalny referencyjny wektor koloru `[L, a, b]` pustego pola tej samej barwy, o kształcie `(3,)`.
        center_ratio: Ułamek szerokości i wysokości pola zachowywany wokół jego środka podczas obliczania jasności,
            z zakresu `(0.0, 1.0]`.

    Returns:
        Wartość `CellState.WHITE`, jeśli obliczona jasność jest większa lub równa progowi, w przeciwnym razie `CellState.BLACK`.
    """
    brightness = compute_piece_brightness(
        cell_background,
        reference_lab=reference_lab,
        center_ratio=center_ratio,
    )
    return CellState.WHITE if brightness >= thresholds["color"] else CellState.BLACK


def classify_piece_colors(
    board: np.ndarray,
    thresholds: dict[str, float],
    empty_reference: dict[CellColor, np.ndarray] | None = None,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
    center_ratio: float = DEFAULT_CENTER_RATIO,
) -> np.ndarray:
    """
    Klasyfikuje kolor bierek na wszystkich polach szachownicy przy użyciu skalibrowanego progu jasności.

    Iteruje po wszystkich polach szachownicy o rozmiarze `BOARD_SIZE x BOARD_SIZE`, wycina ich obrazy i przypisuje im
    kolor na podstawie funkcji `classify_piece_color`. Nie weryfikuje, czy dane pole jest faktycznie zajęte.

    Args:
        board: Wyprostowany obraz całej szachownicy w formacie BGR.
        thresholds: Słownik kalibracyjny zawierający klucz `"color"` zmapowany na liczbowy próg jasności.
        empty_reference: Opcjonalny słownik mapujący kolor pola `CellColor` na referencyjny wektor koloru `[L, a, b]`
            pustego pola o kształcie `(3,)`.
        margin_ratio: Współczynnik marginesu przycinanego z krawędzi pojedynczego pola w funkcji `extract_cell_crop`.
        vertical_shift_ratio: Współczynnik pionowego przesunięcia okna wycinania stosowany w funkcji `extract_cell_crop`.
        center_ratio: Ułamek szerokości i wysokości każdego pola zachowywany wokół jego środka podczas obliczania
            jasności, z zakresu `(0.0, 1.0]`.

    Returns:
        Dwuwymiarowa tablica `np.ndarray` o wymiarach `BOARD_SIZE x BOARD_SIZE` i typie `object`, zawierająca sklasyfikowane
        stany pól (`CellState.WHITE` lub `CellState.BLACK`).
    """
    colors = np.full((BOARD_SIZE, BOARD_SIZE), CellState.EMPTY, dtype=object)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            crop = extract_cell_crop(
                board,
                row,
                col,
                margin_ratio=margin_ratio,
                vertical_shift_ratio=vertical_shift_ratio,
            )
            cell_empty_reference = None
            if empty_reference is not None:
                cell_color = CellColor.get_color_based_on_cell(row, col)
                cell_empty_reference = empty_reference.get(cell_color)

            colors[row, col] = classify_piece_color(
                crop,
                thresholds=thresholds,
                reference_lab=cell_empty_reference,
                center_ratio=center_ratio,
            )
    return colors