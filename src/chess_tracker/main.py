import time
from pathlib import Path

import cv2
import numpy as np

from chess_tracker.board.grid import warp_board
from chess_tracker.board.overlay import draw_grid, draw_hidden_squares, draw_stability
from chess_tracker.board.tracker import BoardTracker
from chess_tracker.pieces.const import BOARD_SIZE, CellState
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
            cv2.imshow("PIECES DETECTION", board_state_overlay(warped_board, board_state))

        cv2.imshow(WINDOW_NAME, overlay)
        elapsed_ms = (time.perf_counter() - start) * 1000
        key = cv2.waitKey(0 if paused else max(1, int(frame_ms - elapsed_ms))) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):  # spacja: pauza / wznowienie
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()


def board_state_overlay(warped_board: np.ndarray, board_state: np.ndarray) -> np.ndarray:
    """
    Tymczasowa metoda tworząca nakładkę na stabilną klatkę, wyprostowanej planszy, ułatwiającą analizę poprawności rozpoznawania pionów.

    Args:
        warped_board: Wyrównany (wyprostowany) obraz planszy w formacie tablicy NumPy
            (np. BGR z OpenCV, kształt ``(H, W, C)`` lub ``(H, W)``).
        board_state: Tablica 8x8 z aktualnym stanem pól planszy
            (wartości zgodne z ``CellState``, np. ``EMPTY``,``WHITE`` oraz pozostałe).

    Returns:
        Nowa tablica NumPy będąca kopią ``warped_board`` z wycentrowanymi napisami ``"W"`` (kolor zielony w BGR: ``(0, 255, 0)``) dla ``CellState.WHITE``
        oraz ``"B"`` (kolor pomarańczowo-żółty w BGR: ``(0, 200, 255)``) dla
        pozostałych niepustych pól.

    """
    view = warped_board.copy()
    h, w = view.shape[:2]
    cell_h, cell_w = h / BOARD_SIZE, w / BOARD_SIZE

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            state = board_state[row, col]
            if state == CellState.EMPTY:
                continue

            cx = int((col + 0.5) * cell_w)
            cy = int((row + 0.5) * cell_h)

            if state == CellState.WHITE:
                label = "W"
                color = (255, 255, 0)
            else:
                label = "B"
                color = (0, 255, 255)

            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            text_x = int(cx - text_w / 2)
            text_y = int(cy + text_h / 2)

            cv2.putText(
                view,
                label,
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    return view


if __name__ == "__main__":
    main()
