import torch
import torchvision
import numpy as np
import time
def screenshot(sct, xyxy):
    if xyxy is not None:
        monitor = dict(
            top=xyxy[1],
            left=xyxy[0],
            width=xyxy[2] - xyxy[0],
            height=xyxy[3] - xyxy[1]
        )
    else:
        monitor = sct.monitors[0]
    return torch.from_numpy(np.array(sct.grab(monitor))[:, :, 2::-1].copy())
def wait_screenshot(sct, xyxy, device, condition, duration=10, interval=.1):
    start = time.perf_counter()
    while True:
        result = condition(screenshot(sct, xyxy).to(device))
        timeout = (time.perf_counter() - start) > duration
        matched = False
        if type(result) == torch.Tensor:
            matched = True
        else:
            matched = bool(result)
        if matched or timeout:
            return result
        time.sleep(interval)
def rgb_to_hsv(rgb):
    rgb = rgb.div(255)
    r, g, b = rgb.unbind(-1)
    maximum, maximum_channel = rgb.max(-1)
    minimum = rgb.min(-1).values
    difference = maximum - minimum
    hue = torch.zeros_like(r)
    difference_not_zero = difference > 1e-8
    indices = difference_not_zero & (maximum_channel == 0)
    hue[indices] = 0 + (g[indices] - b[indices])/6/difference[indices]
    indices = difference_not_zero & (maximum_channel == 1)
    hue[indices] = 1/3 + (b[indices] - r[indices])/6/difference[indices]
    indices = difference_not_zero & (maximum_channel == 2)
    hue[indices] = 2/3 + (r[indices] - g[indices])/6/difference[indices]
    hue = hue.remainder(1)
    maximum_not_zero = maximum > 1e-8
    saturation = torch.zeros_like(r)
    saturation[maximum_not_zero] = difference[maximum_not_zero]/maximum[maximum_not_zero]
    brightness = maximum
    return torch.stack([hue, saturation, brightness])
def rgb_to_brightness(rgb):
    return rgb.max(-1).values/255
def rgb_to_lightness(rgb):
    return (rgb.max(-1).values + rgb.min(-1).values)/2/255
def rgb_to_unit_chw(rgb):
    return rgb.movedim(-1, -3)/255
def rgb_to_circular_hsv_chw(rgb):
    hue, saturation, brightness = rgb_to_hsv(rgb)
    return torch.stack([
        torch.cos(hue*2*torch.pi),
        torch.sin(hue*2*torch.pi),
        saturation,
        brightness,
    ], -3)
def dense_ncc_2d(source, target):
    source_height, source_width = source.shape[-2:]
    target_height, target_width = target.shape[-2:]
    assert source_width >= target_width
    assert source_height >= target_height
    target_area = target_height*target_width
    target_centered = target - target.mean(dim=(-2, -1))[..., None, None]
    # correlation
    # 循環相関を防ぐ、端からはみ出した相関まで含むサイイズ
    full_correlation_width = source_width + target_width - 1
    full_correlation_height = source_height + target_height - 1
    source_frequency = torch.fft.rfft2(source, s=(full_correlation_height, full_correlation_width))
    target_frequency = torch.fft.rfft2(target_centered, s=(full_correlation_height, full_correlation_width))
    full_correlation_frequency = source_frequency*torch.conj(target_frequency)
    full_correlation = torch.fft.irfft2(full_correlation_frequency, s=(full_correlation_height, full_correlation_width))
    # テンプレートが画像内に完全に収まる位置だけのサイズ
    valid_correlation_width = source_width - target_width + 1
    valid_correlation_height = source_height - target_height + 1
    valid_correlation = full_correlation[..., :valid_correlation_height, :valid_correlation_width]
    # deviation_norm
    source_integrated = torch.nn.functional.pad(source.cumsum(-2).cumsum(-1), (1, 0, 1, 0))
    source_sum = (
        source_integrated[..., target_height:, target_width:] #right_bottom
        - source_integrated[..., :-target_height, target_width:] #top_right
        - source_integrated[..., target_height:, :-target_width] #bottom_left
        + source_integrated[..., :-target_height, :-target_width] #top_left
    )
    source_square_integrated = torch.nn.functional.pad(source.square().cumsum(-2).cumsum(-1), (1, 0, 1, 0))
    source_squared_sum = (
        source_square_integrated[..., target_height:, target_width:] #right_bottom
        - source_square_integrated[..., :-target_height, target_width:] #top_right
        - source_square_integrated[..., target_height:, :-target_width] #bottom_left
        + source_square_integrated[..., :-target_height, :-target_width] #top_left
    )
    source_deviation_norm = (source_squared_sum - source_sum.square()/target_area).clamp_min(0).sqrt()
    target_deviation_norm = target_centered.square().sum((-2, -1)).sqrt()
    normalization = source_deviation_norm*target_deviation_norm[..., None, None]
    normalization_not_zero = normalization > 1e-8
    normalized_correlation = torch.zeros_like(valid_correlation)
    normalized_correlation[normalization_not_zero] = valid_correlation[normalization_not_zero]/normalization[normalization_not_zero]
    return normalized_correlation
def sparse_rgb_ncc(image, points, width, height):
    # image.shape == [高さ, 幅, RGB]
    # points.shape == [N*XYRGB]
    assert image.dtype == torch.uint8
    points = torch.as_tensor(points, device=image.device)
    assert points.dtype == torch.long
    x, y, r, g, b = points.view(-1, 5).unbind(-1)
    assert torch.all((0 <= x) & (x < width))
    assert torch.all((0 <= y) & (y < height))
    source = image.div(255).unfold(0, height, 1).unfold(1, width, 1).permute(0, 1, 3, 4, 2)[:, :, y, x, :] # source.shape == [min_y, min_x, N, RGB]
    target = torch.stack([r, g, b], 1).div(255) # target.shape = [N, RGB]
    centered_target = target - target.mean()
    correlation = (source*centered_target[None, None, :, :]).sum((-2, -1)) # correlation.shape == [min_y, min_x]
    source_variance = (source.square().sum((-2, -1)) - source.sum((-2, -1)).square().div(source.shape[-2]*source.shape[-1])).clamp_min(0)
    source_deviation_norm = (source_variance).sqrt()
    target_deviation_norm = centered_target.square().sum().sqrt()
    normalization = source_deviation_norm*target_deviation_norm
    normalized_correlation = torch.where(normalization > 1e-8, correlation / normalization.clamp_min(1e-8), 0)
    return normalized_correlation
def detect_sparse(image, target, correlation_threshold=.5, iou_threshold=.5):
    width, height, points_list = target
    assert type(width) == int and type(height) == int
    assert type(points_list) == list and type(points_list[0]) == tuple
    correlation = torch.stack([sparse_rgb_ncc(image, points, width, height) for points in points_list]) # correlation.shape == [group, min_y, min_x]
    group, y, x = torch.nonzero(correlation > correlation_threshold).unbind(-1)
    score = correlation[group, y, x]
    xyxy = torch.stack((x, y, x + width, y + height), 1)
    keep = torchvision.ops.nms(xyxy.float(), score, iou_threshold)
    return x[keep], y[keep], score[keep], group[keep]
