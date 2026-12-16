import time
from pathlib import Path

import cv2
import numpy as np

from chess_tracker.board.grid import warp_board
from chess_tracker.board.overlay import draw_grid, draw_hidden_squares, draw_stability
from chess_tracker.board.tracker import BoardTracker
from chess_tracker.pieces.board_state import extract_cell_crop
from chess_tracker.pieces.classifier import compute_piece_brightness
from chess_tracker.pieces.const import BOARD_SIZE, CellState, CellColor
from chess_tracker.pieces.pieces_detector import PieceDetector

VIDEO_PATH = Path(__file__).resolve().parents[2] / "data/raw_videos/game1+1.mp4"
WHITE_ON_TOP = True  # na chess.mp4 białe stoją u góry obrazu
WINDOW_NAME = "overlay"


# TODO: develop module for GUI generation
def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    print("opened:", cap.isOpened())
    tracker = BoardTracker(white_on_top=WHITE_ON_TOP)
    piece_detector = PieceDetector(white_on_top=WHITE_ON_TOP)

    paused = False  # w pauzie każdy klawisz (poza spacją i q) = następna klatka
    frame_ms = 1000.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)  # odtwarzanie w tempie nagrania

    while cap.isOpened():
        start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        result = tracker.process(frame)

        overlay = frame.copy()
        if result.grid is not None:
            if result.visible is not None:
                draw_hidden_squares(overlay, result.grid, result.visible)
            draw_grid(overlay, result.grid, result.squares)
        draw_stability(overlay, result.stable, result.visible)

        if result.stable and result.grid is not None:
            warped_board = warp_board(frame, result.grid)
            if not piece_detector.is_calibrated:
                piece_detector.calibrate(warped_board)
            board_state = piece_detector.detect(warped_board)
            cv2.imshow("PIECES DETECTION", board_state_overlay(warped_board, board_state, piece_detector, True))

        cv2.imshow(WINDOW_NAME, overlay)
        elapsed_ms = (time.perf_counter() - start) * 1000
        key = cv2.waitKey(0 if paused else max(1, int(frame_ms - elapsed_ms))) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):  # spacja: pauza / wznowienie
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()


def board_state_overlay(
    warped_board: np.ndarray,
    board_state: np.ndarray,
    piece_detector: PieceDetector | None = None,
    show_values: bool = False,
) -> np.ndarray:
    """
    Tymczasowa metoda tworząca nakładkę na stabilną klatkę, wyprostowanej planszy, ułatwiającą analizę poprawności rozpoznawania pionów.

    Args:
        warped_board: Wyrównany (wyprostowany) obraz planszy w formacie tablicy NumPy (np. BGR z OpenCV, kształt
            `(H, W, C)` lub `(H, W)`).
        board_state: Tablica 8x8 z aktualnym stanem pól planszy (wartości zgodne z `CellState`, np. `EMPTY`,`WHITE`
            oraz pozostałe).
        piece_detector: Opcjonalna instancja `PieceDetector` wykorzystywana do pobrania parametrów wycinka pola,
            progów referencyjnych oraz obliczenia jasności piona. Wymagana, gdy `show_values=True`.
        show_values: Jeśli `True` (oraz podano `piece_detector`), pod etykietą pola wyświetla zaokrągloną do liczby
            całkowitej wartość jasności piona (z funkcji `compute_piece_brightness`). Domyślnie `False`.

    Returns:
        Nowa tablica NumPy będąca kopią `warped_board` z wycentrowanymi napisami: `"W"` (kolor turkusowy w BGR:
        `(255, 255, 0)`) dla `CellState.WHITE`, `"B"` (kolor żółty w BGR: `(0, 255, 255)`) dla pozostałych niepustych
        pól oraz opcjonalnie białą wartością jasności pod etykietą (BGR: `(255, 255, 255)`).

    """
    view = warped_board.copy()
    h, w = view.shape[:2]
    cell_h, cell_w = h / BOARD_SIZE, w / BOARD_SIZE

    font = cv2.FONT_HERSHEY_SIMPLEX

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            state = board_state[row, col]
            if state == CellState.EMPTY:
                continue

            cx = int((col + 0.5) * cell_w)
            cy = int((row + 0.5) * cell_h)

            label = "W" if state == CellState.WHITE else "B"
            color = (255, 255, 0) if state == CellState.WHITE else (0, 255, 255)

            (tw, th), _ = cv2.getTextSize(label, font, 0.8, 2)
            cv2.putText(
                view, label, (int(cx - tw / 2), int(cy + th / 2)),
                font, 0.8, color, 2, cv2.LINE_AA,
            )

            if show_values and piece_detector is not None:
                crop = extract_cell_crop(
                    warped_board,
                    row,
                    col,
                    margin_ratio=piece_detector.margin_ratio,
                    vertical_shift_ratio=piece_detector.vertical_shift_ratio,
                )
                ref = None
                if piece_detector.occupancy_thresholds is not None:
                    cell_color = CellColor.get_color_based_on_cell(row, col)
                    ref = piece_detector.occupancy_thresholds["empty_reference"].get(cell_color)

                l_val = compute_piece_brightness(
                    crop,
                    center_ratio=piece_detector.center_ratio,
                    reference_lab=ref,
                )
                val_text = f"{l_val:.0f}"
                (vw, vh), _ = cv2.getTextSize(val_text, font, 0.45, 1)
                cv2.putText(
                    view, val_text, (int(cx - vw / 2), int(cy + th / 2 + vh + 4)),
                    font, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
                )

    return view


if __name__ == "__main__":
    main()
