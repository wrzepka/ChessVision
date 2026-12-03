"""
TESING FILE FOR CHECKING /pieces logic.
"""

from pathlib import Path

import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    BOARD_SIZE,
    CellState,
    build_board_state,
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.classifier import (
    calibrate_color_threshold,
    classify_whole_board,
    compute_piece_brightness,
)
from chess_tracker.pieces.occupancy import (
    calibrate_occupancy_threshold,
    compute_occupancy_ratio,
    detect_occupancy,
)

SOURCE_PATH = Path(__file__).resolve().parents[1] / "data/calibration/pieces_set_rotated.jpg"
BOARD_BOX_RATIOS = (0.2, 0.88, 0.28, 0.79)
ROTATE_CODE: int | None = None
SAVE_DEBUG_IMAGE = True
DEBUG_OUTPUT_PATH = Path(__file__).resolve().parent / "debug_pieces_grid.png"


def load_single_frame(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Nie udało się odczytać klatki z wideo: {path}")
        return frame

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Nie udało się wczytać obrazu: {path}")
    return img


def crop_board_box(image: np.ndarray, ratios: tuple[float, float, float, float]) -> np.ndarray:
    h, w = image.shape[:2]
    y0 = int(round(h * ratios[0]))
    y1 = int(round(h * ratios[1]))
    x0 = int(round(w * ratios[2]))
    x1 = int(round(w * ratios[3]))
    return image[y0:y1, x0:x1]


def format_stats(label: str, values: list[float]) -> str:
    if not values:
        return f"  {label:10s}: brak próbek"
    arr = np.array(values, dtype=np.float64)
    return (
        f"  {label:10s} | n={len(arr):2d} | "
        f"min={arr.min():.4f} | med={np.median(arr):.4f} | max={arr.max():.4f}"
    )


def render_debug_grid(
        board: np.ndarray,
        pred: np.ndarray,
        margin_ratio: float = 0.18,
        vertical_shift_ratio: float = 0.0,
) -> np.ndarray:
    vis = board.copy()
    h, w = vis.shape[:2]
    cell_h = h / BOARD_SIZE
    cell_w = w / BOARD_SIZE

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            x_left = int(round(c * cell_w))
            y_top = int(round(r * cell_h))
            x_right = int(round((c + 1) * cell_w))
            y_bot = int(round((r + 1) * cell_h))
            cv2.rectangle(vis, (x_left, y_top), (x_right, y_bot), (200, 200, 200), 1)

            shift_y = vertical_shift_ratio * cell_h
            cy0 = int(round(r * cell_h + shift_y + cell_h * margin_ratio))
            cy1 = int(round((r + 1) * cell_h + shift_y - cell_h * margin_ratio))
            cx0 = int(round(c * cell_w + cell_w * margin_ratio))
            cx1 = int(round((c + 1) * cell_w - cell_w * margin_ratio))
            cv2.rectangle(vis, (cx0, cy0), (cx1, cy1), (0, 255, 255), 1)

            state = pred[r, c]
            tag = "E" if state == CellState.EMPTY else ("W" if state == CellState.WHITE else "B")
            color = (255, 255, 0) if tag == "E" else ((0, 255, 0) if tag == "W" else (0, 0, 255))
            cv2.putText(
                vis,
                tag,
                (x_left + 6, y_top + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
    return vis


def main() -> None:
    frame = load_single_frame(SOURCE_PATH)
    board_crop = crop_board_box(frame, BOARD_BOX_RATIOS)
    if ROTATE_CODE is not None:
        board_crop = cv2.rotate(board_crop, ROTATE_CODE)

    expected = standard_initial_board()

    empty_occ: list[float] = []
    occupied_occ: list[float] = []
    white_bright: list[float] = []
    black_bright: list[float] = []

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            cell = extract_cell_crop(board_crop, r, c)
            occ = compute_occupancy_ratio(cell)
            bright = compute_piece_brightness(cell)

            if expected[r, c] == CellState.EMPTY:
                empty_occ.append(occ)
            else:
                occupied_occ.append(occ)

            if expected[r, c] == CellState.WHITE:
                white_bright.append(bright)
            elif expected[r, c] == CellState.BLACK:
                black_bright.append(bright)

    print("=== OCCUPANCY RATIO ===")
    print(format_stats("EMPTY", empty_occ))
    print(format_stats("OCCUPIED", occupied_occ))

    print("\n=== BRIGHTNESS (L\\Lab) ===")
    print(format_stats("WHITE", white_bright))
    print(format_stats("BLACK", black_bright))

    thresholds = {
        "occupancy": calibrate_occupancy_threshold(board_crop, expected_board=expected),
        "color": calibrate_color_threshold(board_crop, expected_board=expected),
    }
    print("\nCalibrated thresholds:", thresholds)

    occ_map = detect_occupancy(board_crop, thresholds)
    color_map = classify_whole_board(board_crop, thresholds)
    pred = build_board_state(occ_map, color_map)

    counts = {state.name: int(np.sum(pred == state)) for state in CellState}
    print("Predicted cell counts:", counts)

    mismatches = [
        (r, c, expected[r, c].name, pred[r, c].name)
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if pred[r, c] != expected[r, c]
    ]
    print(f"Mismatches vs initial board ({len(mismatches)}):")
    for item in mismatches:
        print(" ", item)

    if SAVE_DEBUG_IMAGE:
        debug_img = render_debug_grid(board_crop, pred)
        cv2.imwrite(str(DEBUG_OUTPUT_PATH), debug_img)
        print(f"Saved debug overlay to: {DEBUG_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
