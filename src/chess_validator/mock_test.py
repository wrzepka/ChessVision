import numpy as np
from board_mapper import BoardMapper
from move_validator import MoveValidator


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

mapper = BoardMapper(normal_cam)
validator = MoveValidator(mapper.board)

#normalny ruch białych
status, msg = validator.make_move(mapper.translate_move("e2e4"))
print(status, "|", msg)
print("Aktualna plansza:")
print(mapper.get_piece_matrix(), "\n")

#ruch poza kolejnościa
status, msg = validator.make_move(mapper.translate_move("d2d4"))
print(status, "|", msg)
print("Aktualna plansza:")
print(mapper.get_piece_matrix(), "\n")

#niepoprawny ruch koń skacze prosto
status, msg = validator.make_move(mapper.translate_move("g8g5"))
print(status, "|", msg)
print("Aktualna plansza:")
print(mapper.get_piece_matrix(), "\n")

