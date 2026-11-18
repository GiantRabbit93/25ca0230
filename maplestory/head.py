from pathlib import Path
import torch
from .utils import detect_sparse, dense_ncc_2d, rgb_to_brightness

width, height = 549, 91
target = (width, height, [
    (0, 0, 255, 255, 255, 9, 34, 89, 89, 89, 9, 54, 48, 48, 48, 10, 77, 0, 0, 0, 68, 82, 0, 0, 0, 138, 60, 184, 184, 202, 182, 58, 0, 0, 228, 215, 51, 67, 76, 79, 265, 61, 65, 11, 146, 374, 68, 102, 255, 255, 429, 69, 102, 255, 255, 485, 69, 102, 255, 255, 541, 79, 0, 0, 0, 547, 79, 255, 255, 255, 216, 88, 255, 255, 255)
])
target_potion_empty = torch.load(Path(__file__).parent/'head_potion_empty.pth')
target_portal_scroll_empty = torch.load(Path(__file__).parent/'head_portal_scroll_empty.pth')
target_frail = torch.load(Path(__file__).parent/'head_frail.pth')
def detect(image):
    offset_x, offset_y = 0, 0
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
def hp(image):
    empty = image[25:25+1, 124:124+100, 1] > 127
    return (1 - empty.sum()/empty.numel()).item()
def mp(image):
    empty = image[25:25+1, 277:277+100, 0] > 127
    return (1 - empty.sum()/empty.numel()).item()
def exp(image):
    empty = image[25:25+1, 428:428+100, 2] > 127
    return (1 - empty.sum()/empty.numel()).item()
def potion_empty(image):
    correlation = dense_ncc_2d(image[60:60+13, 124:124+32, 0].div(255), target_potion_empty[..., 0].div(255).to(image.device))
    return (correlation[0, 0, 0] > .95).item()
def portal_scroll_empty(image):
    correlation = dense_ncc_2d(image[60:60+13, 204:204+32, 0].div(255), target_portal_scroll_empty[..., 0].div(255).to(image.device))
    return (correlation[0, 0, 0] > .95).item()
def frail(image):
    correlation = dense_ncc_2d(image[8:8+20, 124:124+100, 0].div(255), target_frail[..., 0].div(255).to(image.device))
    return (correlation.max() > .95).item()
