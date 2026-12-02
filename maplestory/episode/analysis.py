# pytorch
import torch
# maplestory/episode
from .. import character, money, equipment, head, town, damage
# maplestory
LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT = range(7)
def xyxy_center_distance(source_xyxy, target_xyxy):
    if len(source_xyxy) == 0 or len(target_xyxy) == 0:
        return None
    source_xy = source_xyxy[:, 0::2] + (source_xyxy[:, 2::2] - source_xyxy[:, 0::2])/2
    target_xy = target_xyxy[:, 0::2] + (target_xyxy[:, 2::2] - target_xyxy[:, 0::2])/2
    return torch.cdist(source_xy, target_xy)
def xyxy_interpolate(sequence):
    linspace = lambda start, end, num: [round(start + (end - start)/(num - 1)*t) for t in range(num)] if num > 1 else [start]*num
    sequence = sequence.copy()
    start_xyxy = None
    start = None
    length = len(sequence)
    t = 0
    while t < length:
        if sequence[t] is not None and start is None:
            start_xyxy = sequence[t]
        elif sequence[t] is None and start is None:
            start = t
        elif sequence[t] is not None and start is not None and start_xyxy is not None:
            #print(start, t)
            end_xyxy = sequence[t]
            start_min_x, start_min_y, start_max_x, start_max_y = start_xyxy
            end_min_x, end_min_y, end_max_x, end_max_y = end_xyxy
            min_x = linspace(start_min_x, end_min_x, t - start)
            min_y = linspace(start_min_y, end_min_y, t - start)
            max_x = linspace(start_max_x, end_max_x, t - start)
            max_y = linspace(start_max_y, end_max_y, t - start)
            for i in range(t - start):
                sequence[start + i] = [min_x[i], min_y[i], max_x[i], max_y[i]]
            start = None
        elif sequence[t] is not None and start is not None and start_xyxy is None:
            for i in range(t - start):
                sequence[start + i] = sequence[t].copy()
            start = None
        t += 1
    return sequence
def analysis(episode):
    length = len(episode['state'])
    character_xyxy_list = [character.find(state) for state in episode['state']]
    interpolated_character_xyxy_list = [torch.tensor([xyxy] if xyxy is not None else [], dtype=torch.float) for xyxy in xyxy_interpolate(character_xyxy_list)]
    money_xyxy_list = []
    money_confidence_list = []
    equipment_xyxy_list = []
    equipment_confidence_list = []
    loot_xyxy_list = []
    loot_confidence_list = []
    for t in range(length):
        state = episode['state'][t]
        money_min_x, money_min_y, money_max_x, money_max_y, money_confidence, _ = money.detect(state)
        money_xyxy = torch.stack((money_min_x, money_min_y, money_max_x, money_max_y), -1).cpu()
        money_xyxy_list.append(money_xyxy)
        money_confidence_list.append(money_confidence)
        equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y, equipment_confidence, _ = equipment.detect(state)
        equipment_xyxy = torch.stack((equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y), -1).cpu()
        equipment_xyxy_list.append(equipment_xyxy)
        equipment_confidence_list.append(equipment_confidence)
        loot_xyxy_list.append(torch.cat((money_xyxy, equipment_xyxy)))
        loot_confidence_list.append(torch.cat((money_confidence, equipment_confidence)))
    loot_confidence_mean_list = [confidence.mean() if len(confidence) else 0 for confidence in loot_confidence_list]
    character_loot_count_list = []
    for t in range(length):
        if len(loot_xyxy_list[t]) > 0 and len(interpolated_character_xyxy_list[t]):
            character_loot_count_list.append(xyxy_center_distance(loot_xyxy_list[t], interpolated_character_xyxy_list[t]).lt(60).sum())
        else:
            character_loot_count_list.append(0)
    picked_loot_list = [0]*(length - 1)
    for t in range(1, length - 1):
        if episode['action'][t - 1, PICKUP]:
            previous_loot = character_loot_count_list[t - 1]
            for current_loot_scope in range(3):
                if t + current_loot_scope >= length - 1:
                    break
                if episode['action'][t + current_loot_scope, PICKUP]:
                    break
            current_loot = torch.tensor(character_loot_count_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            current_loot_confidence = torch.tensor(loot_confidence_mean_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            picked_loot = previous_loot - (current_loot*current_loot_confidence).mean().round().int().item()
            #print(t, previous_loot, current_loot, current_loot_confidence, (current_loot*current_loot_confidence).mean().round(), picked_loot)
            if picked_loot < 0:
                continue
            picked_loot_list[t - 1] += picked_loot
    damage_count = list()
    for t in range(length):
        state = episode['state'][t]
        min_x, _, _, _, _, _ = damage.detect(state)
        damage_count.append(len(min_x))
    dead = town.is_current(episode['state'][length - 1]) and head.frail(episode['state'][length - 1])
    teleported = town.is_current(episode['state'][length - 1]) and head.portal_scroll_empty(episode['state'][length - 1])
    return dict(
        dead=dead,
        teleported=teleported,
        picked_loot=picked_loot_list,
        character_xyxy=character_xyxy_list,
        interpolated_character_xyxy=interpolated_character_xyxy_list,
        money_xyxy=money_xyxy_list,
        money_confidence=money_confidence_list,
        equipment_xyxy=equipment_xyxy_list,
        equipment_confidence=equipment_confidence_list,
        loot_xyxy=loot_xyxy_list,
        loot_confidence=loot_confidence_list,
        loot_confidence_mean=loot_confidence_mean_list,
        character_loot_count=character_loot_count_list,
        damage_count=damage_count
    )
