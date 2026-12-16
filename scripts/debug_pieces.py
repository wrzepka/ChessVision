"""
TESTING FILE FOR CHECKING /pieces logic.
"""

from pathlib import Path

import cv2
import numpy as np

from chess_tracker.pieces.board_state import (
    build_board_state,
    extract_cell_crop,
    standard_initial_board,
)
from chess_tracker.pieces.const import BOARD_SIZE, CellState, CellColor
from chess_tracker.pieces.classifier import (
    calibrate_color_threshold,
    classify_piece_colors,
    compute_piece_brightness,
)
from chess_tracker.pieces.occupancy import (
    calibrate_occupancy_threshold,
    compute_cell_distance,
    detect_occupancy,
)

SOURCE_PATH = Path(__file__).resolve().parents[1] / "data/calibration/pieces_set_rotated.jpg"
BOARD_BOX_RATIOS = (0.2, 0.88, 0.28, 0.79)
ROTATE_CODE: int | None = None
SAVE_DEBUG_IMAGE = True
DEBUG_OUTPUT_PATH = Path(__file__).resolve().parent / "debug_pieces_grid.png"

MARGIN_RATIO = 0.20
VERTICAL_SHIFT_RATIO = 0.0
CENTER_RATIO = 0.8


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
        return f"  {label:16s}: brak próbek"
    arr = np.array(values, dtype=np.float64)
    return (
        f"  {label:16s} | n={len(arr):2d} | "
        f"min={arr.min():6.2f} | med={np.median(arr):6.2f} | max={arr.max():6.2f}"
    )


def render_debug_grid(
        board: np.ndarray,
        pred: np.ndarray,
        margin_ratio: float = MARGIN_RATIO,
        vertical_shift_ratio: float = VERTICAL_SHIFT_RATIO,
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

    thresholds = {
        "occupancy": calibrate_occupancy_threshold(
            board_crop,
            expected_board=expected,
            margin_ratio=MARGIN_RATIO,
            vertical_shift_ratio=VERTICAL_SHIFT_RATIO,
            center_ratio=CENTER_RATIO,
        ),
        "color": calibrate_color_threshold(board_crop, expected_board=expected),
    }

    occupancy_dict = thresholds["occupancy"]
    threshold_map = occupancy_dict["thresholds"]
    empty_reference = occupancy_dict["empty_reference"]

    empty_dists: dict[CellColor, list[float]] = {color: [] for color in CellColor}
    occupied_dists: dict[CellColor, list[float]] = {color: [] for color in CellColor}
    white_bright: list[float] = []
    black_bright: list[float] = []

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            cell = extract_cell_crop(
                board_crop,
                r,
                c,
                margin_ratio=MARGIN_RATIO,
                vertical_shift_ratio=VERTICAL_SHIFT_RATIO,
            )
            cell_color = CellColor.get_color_based_on_cell(r, c)
            dist = compute_cell_distance(cell, empty_reference[cell_color], center_ratio=CENTER_RATIO)
            bright = compute_piece_brightness(cell)

            if expected[r, c] == CellState.EMPTY:
                empty_dists[cell_color].append(dist)
            else:
                occupied_dists[cell_color].append(dist)

            if expected[r, c] == CellState.WHITE:
                white_bright.append(bright)
            elif expected[r, c] == CellState.BLACK:
                black_bright.append(bright)

    print("=== OCCUPANCY DISTANCE (Lab) ===")
    for color in CellColor:
        print(format_stats(f"{color.name} EMPTY", empty_dists[color]))
        print(format_stats(f"{color.name} OCCUPIED", occupied_dists[color]))

    print("\n=== BRIGHTNESS (L\\Lab) ===")
    print(format_stats("WHITE", white_bright))
    print(format_stats("BLACK", black_bright))

    print("\n=== CALIBRATED THRESHOLDS ===")
    print(f"  LIGHT thresh={threshold_map[0, 0]:.2f} | empty_ref={np.round(empty_reference[CellColor.LIGHT], 1)}")
    print(f"  DARK  thresh={threshold_map[0, 1]:.2f} | empty_ref={np.round(empty_reference[CellColor.DARK], 1)}")
    print(f"  COLOR thresh={thresholds['color']:.2f}")

    occ_map = detect_occupancy(
        board_crop,
        thresholds,
        margin_ratio=MARGIN_RATIO,
        vertical_shift_ratio=VERTICAL_SHIFT_RATIO,
        center_ratio=CENTER_RATIO,
    )
    color_map = classify_piece_colors(board_crop, thresholds)
    pred = build_board_state(occ_map, color_map)

    counts = {state.name: int(np.sum(pred == state)) for state in CellState}
    print("\nPredicted cell counts:", counts)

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