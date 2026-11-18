from pathlib import Path
import torch
import torchvision
from .utils import screenshot, dense_ncc_2d, rgb_to_brightness
target = torch.load(Path(__file__).parent/'merchant.pth')
correlation_threshold = .7
iou_threshold = .5
width, height = 59, 100
offset_x, offset_y = -18, -7
button_potion = 459, 176
button_portal_scroll = 332, 288
button_exit = 460, 341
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
def is_current(image):
    min_x, min_y, max_x, max_y, score, group = detect(image[191:191+height, 64:64+width])
    return len(min_x) > 0
def enter(sct, xyxy):
    if xyxy is None:
        return
    min_x, min_y, max_x, max_y, score, group = detect(screenshot(sct, xyxy))
    if len(min_x) > 0:
        x = xyxy[0] + min_x + (max_x - min_x)/2
        y = xyxy[1] + min_y + (max_y - min_y)/2
        return x, y
def enter_potion(sct, xyxy):
    offset_x, offset_y, _, _ = xyxy
    button_x, button_y = button_potion
    return offset_x + button_x, offset_y + button_y
def enter_portal_scroll(sct, xyxy):
    offset_x, offset_y, _, _ = xyxy
    button_x, button_y = button_portal_scroll
    return offset_x + button_x, offset_y + button_y
def enter_exit(sct, xyxy):
    offset_x, offset_y, _, _ = xyxy
    button_x, button_y = button_exit
    return offset_x + button_x, offset_y + button_y
