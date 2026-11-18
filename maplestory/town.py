from .utils import detect_sparse

width, height = 131, 16
target = (width, height, [
    (49, 9, 255, 255, 255, 57, 2, 255, 255, 255, 73, 1, 255, 255, 255, 88, 2, 255, 255, 255, 104, 2, 255, 255, 255, 120, 2, 255, 255, 255, 53, 11, 0, 0, 0, 55, 10, 255, 255, 255, 73, 4, 32, 32, 32, 74, 5, 255, 255, 255, 85, 4, 0, 0, 0, 86, 7, 255, 255, 255, 102, 5, 32, 32, 32, 106, 6, 255, 255, 255, 121, 5, 0, 0, 0, 120, 6, 255, 255, 255)
])
def detect(image):
    offset_x, offset_y = 0, 0
    x, y, score, group = detect_sparse(image, target, .9)
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    return min_x, min_y, max_x, max_y, score, group
def is_current(image):
    if image is None: return False
    min_x, min_y, max_x, max_y, score, group = detect(image[98:98+height, 11:11+width])
    return len(min_x) > 0
