import torch
from .utils import detect_sparse
width, height = 549, 399
target = (width, height, [
    (0, 0, 153, 153, 153, 40, 29, 153, 153, 153, 516, 28, 153, 153, 153, 96, 157, 153, 0, 255, 510, 163, 153, 153, 153, 127, 266, 153, 0, 255, 156, 270, 153, 153, 153, 46, 273, 153, 153, 153, 46, 313, 153, 153, 153, 45, 332, 153, 153, 255, 47, 351, 153, 153, 153, 47, 360, 153, 153, 255, 47, 390, 153, 153, 153, 34, 335, 153, 153, 153, 107, 333, 153, 153, 153)
])
play_button = (71, 297)
def detect(image):
    width, height = 549, 399
    offset_x, offset_y = 0, 0
    x, y, score, group = detect_sparse(image, target, .9)
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    return min_x, min_y, max_x, max_y, score, group
def find(image):
    if image is None: return None
    min_x, min_y, max_x, max_y, _, _ = detect(image)
    xyxy = torch.stack((min_x, min_y, max_x, max_y), -1).tolist()
    return xyxy[0] if len(xyxy) > 0 else None
def enter_play(sct, xyxy):
    if xyxy is None: return
    x, y, _, _ = xyxy
    return x + play_button[0], y + play_button[1]
def is_current(image):
    if image is None: return False
    min_x, min_y, max_x, max_y, score, group = detect(image)
    return len(min_x) > 0
