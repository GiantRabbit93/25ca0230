import torch
from .utils import detect_sparse

width, height = 25, 32
target = (width, height, [
    (15, 0, 28, 29, 32, 15, 2, 213, 213, 213, 15, 5, 255, 51, 17, 15, 7, 255, 59, 17, 15, 9, 255, 77, 17, 15, 12, 255, 102, 17, 15, 15, 255, 136, 17, 15, 18, 255, 161, 0, 15, 20, 255, 179, 0, 15, 26, 255, 229, 42, 15, 27, 255, 247, 170, 15, 30, 29, 31, 31)
])
def detect(image):
    offset_x, offset_y = 0, 0
    x, y, score, group = detect_sparse(image, target, .9)
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    return min_x, min_y, max_x, max_y, score, group
def count(image):
    min_x, min_y, max_x, max_y, score, group = detect(image)
    return len(min_x)
def find(image):
    min_x, min_y, max_x, max_y, _, _ = detect(image)
    xyxy = torch.stack((min_x, min_y, max_x, max_y), -1).tolist()
    return xyxy[0] if len(xyxy) > 0 else None
