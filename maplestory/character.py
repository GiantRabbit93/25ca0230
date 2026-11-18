from pathlib import Path
import torch
import torchvision
from .utils import dense_ncc_2d, rgb_to_brightness
target = torch.load(Path(__file__).parent/'character.pth')
target_attacking = (43, 63, [
    (6, 22, 255, 255, 255, 13, 22, 255, 255, 255, 18, 22, 255, 255, 255, 24, 22, 255, 255, 255, 35, 21, 255, 255, 255, 6, 26, 255, 255, 238, 13, 26, 255, 255, 238, 19, 26, 255, 255, 238, 26, 26, 255, 255, 238, 34, 26, 255, 255, 238, 6, 31, 238, 255, 204, 14, 31, 238, 255, 204, 23, 31, 238, 255, 204, 6, 34, 221, 255, 187, 13, 34, 221, 255, 187, 9, 39, 193, 252, 162, 10, 42, 188, 251, 124),
    (7, 19, 230, 248, 252, 13, 20, 230, 248, 252, 19, 20, 230, 248, 252, 26, 20, 230, 248, 252, 35, 20, 230, 248, 252, 9, 25, 224, 247, 241, 16, 25, 224, 247, 241, 23, 25, 224, 247, 241, 38, 25, 224, 247, 241, 18, 31, 198, 245, 222, 27, 36, 188, 245, 201, 22, 40, 177, 244, 189)
])
correlation_threshold = .5
iou_threshold = .5
width, height = 43, 65
offset_x, offset_y = 0, 0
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
    min_x, min_y, max_x, max_y, _, _ = detect(image)
    xyxy = torch.stack((min_x, min_y, max_x, max_y), -1).tolist()
    return xyxy[0] if len(xyxy) > 0 else None
