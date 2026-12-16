import numpy as np
from board_mapper import BoardMapper
from move_validator import MoveValidator


normal_cam = np.array(
    [
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ],
    dtype=np.int8,
)

test_cases = [
    ("NORMAL (białe dół)", normal_cam, "e2e4"),
    ("WHITE_RIGHT (białe prawa)", np.rot90(normal_cam, 1), "g5e5"),
    ("FLIPPED (białe góra)", np.rot90(normal_cam, 2), "d7d5"),
    ("WHITE_LEFT (białe lewa)", np.rot90(normal_cam, 3), "b4d4"),
]

for label, cam_matrix, cam_move in test_cases:
  print(f"=== {label} ===")
  mapper = BoardMapper(cam_matrix)
  validator = MoveValidator(mapper.board)

  translated = mapper.translate_move(cam_move)
  status, msg = validator.make_move(translated)

  print(f"Wykryta orientacja: {mapper.orientation.name}")
  print(f"Ruch z kamery: {cam_move} -> Przetłumaczony: {translated}")
  print(f"{status.name} | {msg}")
  print(mapper.get_piece_matrix(), "\n")


normal_cam = np.array([
    [-1, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1, -1, -1, -1],
    [ 0,  0,  0,  0,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0,  0,  0,  0],
    [ 1,  1,  1,  1,  1,  1,  1,  1],
    [ 1,  1,  1,  1,  1,  1,  1,  1],
], dtype=np.int8)


mapper = BoardMapper(np.rot90(normal_cam, 1))
validator = MoveValidator(mapper.board, white_name="Jasio", black_name="Kotek")

print(f"Wykryta orientacja: {mapper.orientation.name}\n")


moves = [
    "g5e5",  # 1. e4       (e2e4)
    "b5d5",  # 1... e5     (e7e5)
    "h6e3",  # 2. Bc4      (f1c4)
    "g4e4",  # BŁĄD: d2d4  (ruch białych poza kolejnością)
    "a2c3",  # 2... Nc6    (b8c6)
    "h4d8",  # 3. Qh5      (d1h5)
    "a7d7",  # BŁĄD: g8g5  (nielegalny ruch skoczka prosto)
    "a7c6",  # 3... Nf6    (g8f6)
    "d8b6",  # 4. Qxf7#    (h5f7 - SZACH-MAT!)
]

for cam_move in moves:
    translated = mapper.translate_move(cam_move)
    status, msg = validator.make_move(translated)
    print(f"[{cam_move} -> {translated}] {status.name} | {msg}")

print("\nKońcowy stan planszy:")
print(mapper.get_piece_matrix())

print("\nWygenerowany PGN:")
print(validator.get_pgn())

# Zapis do pliku
validator.save_pgn("mat_szewski.pgn")
print("\nZapisano partię do pliku mat_szewski.pgn")