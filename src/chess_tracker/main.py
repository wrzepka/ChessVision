import time
from pathlib import Path

import cv2

from chess_tracker.board.overlay import draw_grid, draw_hidden_squares, draw_stability
from chess_tracker.board.tracker import BoardTracker

VIDEO_PATH = Path(__file__).resolve().parents[2] / "data/raw_videos/chess.mp4"
WHITE_ON_TOP = True           # na chess.mp4 białe stoją u góry obrazu
WINDOW_NAME = "overlay"


def main():
    """Uruchamia podgląd: czyta wideo, śledzi planszę i rysuje wynik na każdej klatce.

    Przyjmuje: nic (ścieżka wideo i orientacja planszy są w stałych na górze pliku).
    Zwraca: nic. Spacja - pauza / krok po klatce, q - koniec.
    """
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    print("opened:", cap.isOpened())
    tracker = BoardTracker(white_on_top=WHITE_ON_TOP)
    paused = False                # w pauzie każdy klawisz (poza spacją i q) = następna klatka
    frame_ms = 1000.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)   # odtwarzanie w tempie nagrania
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

        cv2.imshow(WINDOW_NAME, overlay)
        elapsed_ms = (time.perf_counter() - start) * 1000
        key = cv2.waitKey(0 if paused else max(1, int(frame_ms - elapsed_ms))) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):      # spacja: pauza / wznowienie
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
