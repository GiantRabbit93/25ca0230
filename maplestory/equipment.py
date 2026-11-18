from pathlib import Path
import torch
from .utils import detect_sparse, dense_ncc_2d

width, height = 33, 33
offset_x, offset_y = 0, 0
target = (width, height, [
    (6, 22, 149, 106, 0, 10, 24, 255, 255, 161, 11, 27, 174, 136, 0, 13, 21, 255, 247, 111, 16, 21, 238, 204, 0, 16, 17, 221, 42, 17, 17, 14, 255, 225, 115, 22, 11, 195, 34, 13, 23, 9, 251, 225, 64, 27, 7, 183, 59, 8),
    (6, 4, 4, 106, 195, 23, 4, 0, 68, 145, 3, 6, 200, 4, 8, 11, 8, 213, 47, 68, 23, 6, 200, 17, 21, 5, 13, 0, 72, 153, 13, 17, 0, 85, 187, 24, 12, 0, 89, 179, 24, 16, 238, 238, 238, 9, 25, 255, 255, 255, 12, 26, 255, 255, 255)
])
def detect(image):
    x, y, score, group = detect_sparse(image, target, .9)
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    return min_x, min_y, max_x, max_y, score, group
def find(image):
    min_x, min_y, max_x, max_y, _, _ = detect(image)
    xyxy = torch.stack((min_x, min_y, max_x, max_y), -1).tolist()
    return xyxy[0] if len(xyxy) > 0 else None
