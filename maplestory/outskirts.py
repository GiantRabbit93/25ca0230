from .utils import detect_sparse

feature = (131, 16, [
    (59, 1, 255, 255, 255, 74, 1, 255, 255, 255, 89, 1, 255, 255, 255, 104, 1, 255, 255, 255, 119, 1, 255, 255, 255, 58, 8, 0, 0, 0, 62, 11, 255, 255, 255, 74, 6, 16, 16, 16, 78, 7, 255, 255, 255, 86, 5, 16, 16, 16, 86, 8, 255, 255, 255, 99, 7, 0, 0, 0, 101, 7, 255, 255, 255, 121, 4, 32, 32, 32, 120, 6, 255, 255, 255)
])
def detect(image):
    width, height = 131, 16
    offset_x, offset_y = 0, 0
    x, y, score, group = detect_sparse(image, feature, .9)
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    return min_x, min_y, max_x, max_y, score, group
def is_current(image):
    if image is None: return False
    min_x, min_y, max_x, max_y, score, group = detect(image[98:98+16, 11:11+131])
    return len(min_x) > 0
