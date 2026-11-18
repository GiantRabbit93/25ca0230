from .utils import detect_sparse

width, height = 30, 36
target = (width, height, [
    (20, 0, 91, 91, 91, 20, 1, 252, 252, 252, 20, 3, 126, 62, 236, 20, 6, 119, 34, 238, 20, 10, 153, 34, 238, 20, 12, 170, 34, 238, 20, 15, 204, 34, 238, 20, 18, 221, 17, 238, 20, 20, 238, 17, 238, 20, 23, 238, 17, 221, 20, 27, 255, 255, 255, 20, 28, 85, 85, 85),
    (13, 0, 12, 12, 12, 13, 1, 254, 254, 254, 13, 3, 121, 55, 237, 13, 5, 120, 53, 237, 13, 7, 119, 34, 238, 13, 9, 136, 34, 238, 13, 12, 153, 34, 238, 13, 15, 170, 34, 238, 13, 18, 204, 34, 238, 13, 22, 221, 17, 238, 13, 25, 238, 17, 238, 13, 28, 238, 17, 221, 13, 32, 255, 255, 255, 13, 34, 0, 0, 0)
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
