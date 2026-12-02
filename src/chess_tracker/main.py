from pathlib import Path
import cv2
import numpy as np

# --- ścieżki ---
VIDEO_PATH = Path(__file__).resolve().parents[2] / "data/raw_videos/chess.mp4"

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

# --- rysowanie ---
LINE_LENGTH = 2000
LINE_COLOR = (0, 255, 0)      # BGR
LINE_THICKNESS = 2
WINDOW_NAME = "overlay"

# --- obszar zainteresowania (ROI) ---
ROI_MARGIN = (0.25, 0.1)   # ile szerokości i wysokości obciąć z każdej strony (20% i 10%)
ROI_SHIFT = (-0.05,0.0)



def preprocess(frame):
    """Zwraca obraz w skali szarości po rozmyciu oraz mapę krawędzi."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    return gray, edges


def make_roi_mask(shape):
    """Maska: 255 w prostokącie ROI, 0 poza nim."""
    h, w = shape[:2]
    mx, my = int(w * ROI_MARGIN[0]), int(h * ROI_MARGIN[1])
    dx, dy = int(w * ROI_SHIFT[0]), int(h * ROI_SHIFT[1])

    x1, x2 = mx + dx, w - mx + dx
    y1, y2 = my + dy, h - my + dy

    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)

    mask = np.zeros((h, w), np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask

def detect_corners(gray,mask = None):
    """Zwraca narożniki jako tablicę (N, 2) z kolumnami x, y."""
    corners = cv2.goodFeaturesToTrack(gray, MAX_CORNERS, CORNER_QUALITY,
                                      CORNER_MIN_DISTANCE, mask=mask)
    return corners.reshape(-1, 2) if corners is not None else np.empty((0, 2))


def detect_lines(edges):
    """Zwraca linie Hougha jako tablicę (N, 2) z kolumnami rho, theta."""
    lines = cv2.HoughLines(edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESHOLD)
    return lines[:, 0] if lines is not None else np.empty((0, 2))


def filter_lines_by_corners(lines, corners):
    """Zostawia linie, na których leży co najmniej MIN_CORNERS narożników."""
    if len(corners) == 0:
        return []
    xs, ys = corners[:, 0], corners[:, 1]
    kept = []
    for rho, theta in lines:
        dist = np.abs(xs * np.cos(theta) + ys * np.sin(theta) - rho)
        n = int((dist < TOL).sum())
        if n >= MIN_CORNERS:
            kept.append((rho, theta, n))
    return kept


def line_endpoints(rho, theta):
    """Zamienia linię (rho, theta) na dwa punkty do narysowania."""
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    p1 = (int(x0 - LINE_LENGTH * b), int(y0 + LINE_LENGTH * a))
    p2 = (int(x0 + LINE_LENGTH * b), int(y0 - LINE_LENGTH * a))
    return p1, p2


def draw_lines(frame, lines):
    overlay = frame.copy()
    for rho, theta, _ in lines:
        p1, p2 = line_endpoints(rho, theta)
        cv2.line(overlay, p1, p2, LINE_COLOR, LINE_THICKNESS)
    return overlay


def process_frame(frame, mask = None):
    gray, edges = preprocess(frame)
    edges = cv2.bitwise_and(edges, edges, mask=mask)   # krawędzie tylko w ROI
    corners = detect_corners(gray, mask)
    lines = detect_lines(edges)
    kept = filter_lines_by_corners(lines, corners)
    overlay = draw_lines(frame, kept)
    x, y, w, h = cv2.boundingRect(mask)                # podgląd ROI na obrazie
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), 1)
    return overlay


def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    print("opened:", cap.isOpened())
    frame_between_mask = 0
    mask = None
    while cap.isOpened():
        frame_between_mask +=1
        ret, frame = cap.read()
        if not ret:
            break
        if mask is None:
            mask = make_roi_mask(frame.shape)
        cv2.imshow(WINDOW_NAME, process_frame(frame, mask) if frame_between_mask%5==0 else frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()