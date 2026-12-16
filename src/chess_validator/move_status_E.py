from enum import Enum


class MoveStatus(Enum):
    OK = "OK"
    ILLEGAL_MOVE = "ILLEGAL_MOVE"
    INVALID_FORMAT = "INVALID_FORMAT"
