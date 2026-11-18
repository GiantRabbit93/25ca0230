from pathlib import Path
import torch
import torchvision
from .utils import dense_ncc_2d, rgb_to_brightness
target = torch.load(Path(__file__).parent/'money.pth')
correlation_threshold = .55
iou_threshold = .5
width, height = 30, 30
offset_x, offset_y = -7, 0
def detect(image):
    correlation = dense_ncc_2d(rgb_to_brightness(image), rgb_to_brightness(target.to(image.device)))
    group, y, x = torch.nonzero(correlation > correlation_threshold).unbind(-1)
    score = correlation[group, y, x]
    min_x = x + offset_x
    min_y = y + offset_y
    max_x = min_x + width
    max_y = min_y + height
    xyxy = torch.stack((min_x, min_y, max_x, max_y), 1)
    keep = torchvision.ops.nms(xyxy.float(), score, iou_threshold)
    return min_x[keep], min_y[keep], max_x[keep], max_y[keep], score[keep], group[keep]
def find(image):
    xyxy = find_all(image)
    return xyxy[0] if len(xyxy) > 0 else None
def count(image):
    min_x, min_y, max_x, max_y, score, group = detect(image)
    return len(min_x)
def find_all(image):
    min_x, min_y, max_x, max_y, _, _ = detect(image)
    return torch.stack((min_x, min_y, max_x, max_y), -1).tolist()
