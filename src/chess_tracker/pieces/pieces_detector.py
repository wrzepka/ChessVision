import numpy as np

from chess_tracker.pieces.board_state import standard_initial_board, build_board_state
from chess_tracker.pieces.classifier import calibrate_color_threshold, classify_piece_colors
from chess_tracker.pieces.const import DEFAULT_MARGIN_RATIO, DEFAULT_VERTICAL_SHIFT_RATIO, DEFAULT_CENTER_RATIO, \
    DEFAULT_OCC_FALLBACK_THRESHOLD, DEFAULT_COLOR_FALLBACK_THRESHOLD
from chess_tracker.pieces.occupancy import calibrate_occupancy_threshold, detect_occupancy


class PieceDetector:
    """
    Kalibruje modele zajętości i koloru pionów oraz wykrywa stan planszy szachowej.

    Zarządza progami detekcji zajętości pól oraz klasyfikacji koloru bierek na wyprostowanym obrazie planszy. Przed
    wywołaniem `detect` wymagana jest kalibracja za pomocą `calibrate`.

    Attributes:
        white_on_top: Określa, czy białe bierki znajdują się na górze planszy.
        margin_ratio: Współczynnik marginesu przycinania krawędzi pola.
        vertical_shift_ratio: Współczynnik przesunięcia pionowego obszaru próbkowania.
        center_ratio: Współczynnik rozmiaru centralnego obszaru analizowanego pola.
        occ_fallback_thresh: Awaryjny próg detekcji zajętości stosowany podczas kalibracji.
        color_fallback_thresh: Awaryjny próg klasyfikacji koloru stosowany podczas kalibracji.
        occupancy_thresholds: Skalibrowane parametry progów zajętości lub `None` przed kalibracją.
        color_threshold: Skalibrowany próg rozróżniania koloru pionów lub `None` przed kalibracją.
    """
    def __init__(
            self,
            white_on_top: bool = False,
            margin_ratio: float = DEFAULT_MARGIN_RATIO,
            vertical_shift_ratio: float = DEFAULT_VERTICAL_SHIFT_RATIO,
            center_ratio: float = DEFAULT_CENTER_RATIO,
            occ_fallback_thresh: float = DEFAULT_OCC_FALLBACK_THRESHOLD,
            color_fallback_thresh: float = DEFAULT_COLOR_FALLBACK_THRESHOLD,
    ) -> None:
        """
        Inicjalizuje detektor bierków z podanymi parametrami geometrii i progów.

        Args:
            white_on_top: Czy białe bierki znajdują się na górze planszy.
            margin_ratio: Współczynnik marginesu pola.
            vertical_shift_ratio: Współczynnik przesunięcia pionowego.
            center_ratio: Współczynnik centralnego obszaru pola.
            occ_fallback_thresh: Awaryjny próg zajętości dla kalibracji.
            color_fallback_thresh: Awaryjny próg koloru dla kalibracji.
        """
        self.white_on_top = white_on_top
        self.margin_ratio = margin_ratio
        self.vertical_shift_ratio = vertical_shift_ratio
        self.center_ratio = center_ratio
        self.occ_fallback_thresh = occ_fallback_thresh
        self.color_fallback_thresh = color_fallback_thresh
        self.occupancy_thresholds: dict[str, object] | None = None
        self.color_threshold: float | None = None

    @property
    def is_calibrated(self) -> bool:
        """
        Zwraca `True`, jeśli zarówno progi zajętości, jak i koloru są skalibrowane.
        """
        return self.occupancy_thresholds is not None and self.color_threshold is not None

    def calibrate(self, warped_board: np.ndarray, expected_board: np.ndarray | None = None) -> None:
        """
        Kalibruje progi zajętości i koloru na podstawie wyprostowanego obrazu planszy.

        Args:
            warped_board: Wyprostowany obraz planszy w postaci tablicy NumPy.
            expected_board: Oczekiwany układ planszy BOARD_SIZE x BOARD_SIZE z wartościami `CellState`. Gdy `None`, przyjmuje standardowe
                ustawienie początkowe z uwzględnieniem `white_on_top`.
        """
        if expected_board is None:
            expected_board = standard_initial_board(white_on_top=self.white_on_top)

        self.occupancy_thresholds = calibrate_occupancy_threshold(
            warped_board,
            expected_board=expected_board,
            margin_ratio=self.margin_ratio,
            vertical_shift_ratio=self.vertical_shift_ratio,
            center_ratio=self.center_ratio,
            fallback_thresh=self.occ_fallback_thresh,
        )
        self.color_threshold = calibrate_color_threshold(
            warped_board,
            expected_board=expected_board,
            margin_ratio=self.margin_ratio,
            vertical_shift_ratio=self.vertical_shift_ratio,
            fallback_thresh=self.color_fallback_thresh,
            center_ratio=self.center_ratio,
            empty_reference=self.occupancy_thresholds["empty_reference"],
        )

        print("OCC THRESHOLD =", self.occupancy_thresholds)
        print("COLOR_THRESHOLD =", self.color_threshold)

    def detect(self, warped_board: np.ndarray) -> np.ndarray:
        """
        Rozpoznaje stan wszystkich pól na wyprostowanym obrazie planszy.

        Args:
            warped_board: Wyprostowany obraz planszy w postaci tablicy NumPy.

        Returns:
            Tablica NumPy o kształcie `BOARD_SIZE x BOARD_SIZE` zawierająca wykryte wartości `CellState`.

        Raises:
            RuntimeError: Gdy detektor nie został wcześniej skalibrowany metodą `calibrate`.
        """
        if self.occupancy_thresholds is None or self.color_threshold is None:
            raise RuntimeError("PieceDetector must be calibrated before calling detect().")

        occupancy_cfg: dict[str, object] = {"occupancy": self.occupancy_thresholds}
        color_cfg: dict[str, float | int] = {"color": self.color_threshold}

        occupancy = detect_occupancy(
            warped_board,
            thresholds=occupancy_cfg,
            margin_ratio=self.margin_ratio,
            vertical_shift_ratio=self.vertical_shift_ratio,
            center_ratio=self.center_ratio,
        )
        colors = classify_piece_colors(
            warped_board,
            thresholds=color_cfg,
            empty_reference=self.occupancy_thresholds["empty_reference"],
            margin_ratio=self.margin_ratio,
            vertical_shift_ratio=self.vertical_shift_ratio,
            center_ratio=self.center_ratio,
        )
        return build_board_state(occupancy, colors)

    def reset(self) -> None:
        """
        Czyści skalibrowane progi zajętości oraz koloru, przywracając stan niekalibrowany.
        """
        self.occupancy_thresholds = None
        self.color_threshold = None
