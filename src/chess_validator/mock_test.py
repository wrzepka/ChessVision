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
