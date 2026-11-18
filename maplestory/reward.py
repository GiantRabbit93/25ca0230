import torch
from utils import xyxy_center_distance, xyxy_interpolate
from . import character, money, equipment, town, head, Enviroment
def calculate_episode_reward(episode):
    length = len(episode['state'])
    character_xyxy_list = [character.find(state) for state in episode['state']]
    interpolated_character_xyxy_list = [torch.tensor([xyxy] if xyxy is not None else [], dtype=torch.float) for xyxy in xyxy_interpolate(character_xyxy_list)]
    money_xyxy_list = []
    money_score_list = []
    equipment_xyxy_list = []
    equipment_score_list = []
    loot_xyxy_list = []
    loot_score_list = []
    for t in range(length):
        state = episode['state'][t]
        money_min_x, money_min_y, money_max_x, money_max_y, money_score, _ = money.detect(state)
        money_xyxy = torch.stack((money_min_x, money_min_y, money_max_x, money_max_y), -1)
        money_xyxy_list.append(money_xyxy)
        money_score_list.append(money_score)
        equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y, equipment_score, _ = equipment.detect(state)
        equipment_xyxy = torch.stack((equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y), -1)
        equipment_xyxy_list.append(equipment_xyxy)
        equipment_score_list.append(equipment_score)
        loot_xyxy_list.append(torch.cat((money_xyxy, equipment_xyxy)))
        loot_score_list.append(torch.cat((money_score, equipment_score)))
    loot_score_mean_list = [score.mean() if len(score) else 0 for score in loot_score_list]
    character_loot_count_list = []
    for t in range(length):
        if len(loot_xyxy_list[t]) > 0 and len(interpolated_character_xyxy_list[t]):
            character_loot_count_list.append(xyxy_center_distance(loot_xyxy_list[t], interpolated_character_xyxy_list[t]).lt(60).sum())
        else:
            character_loot_count_list.append(0)
    reward = torch.zeros(length - 1)
    for t in range(1, length):
        if t == length - 1:
            if town.is_current(episode['state'][t]) and head.frail(episode['state'][t]):
                reward[t - 1] -= 1
        elif episode['action'][t - 1, Enviroment.PICKUP]:
            previous_loot = character_loot_count_list[t - 1]
            for current_loot_scope in range(3):
                if t + current_loot_scope >= length - 1:
                    break
                if episode['action'][t + current_loot_scope, Enviroment.PICKUP]:
                    break
            current_loot = torch.tensor(character_loot_count_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            current_loot_score = torch.tensor(loot_score_mean_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            picked_loot = previous_loot - (current_loot*current_loot_score).mean().round()
            #print(t, previous_loot, current_loot, current_loot_score, (current_loot*current_loot_score).mean().round(), picked_loot)
            if picked_loot < 0:
                continue
            reward[t - 1] += picked_loot
    return reward, {
        'character_xyxy':character_xyxy_list,
        'interpolated_character_xyxy':interpolated_character_xyxy_list,
        'money_xyxy':money_xyxy_list,
        'money_score':money_score_list,
        'equipment_xyxy':equipment_xyxy_list,
        'equipment_score':equipment_score_list,
        'loot_xyxy':loot_xyxy_list,
        'loot_score':loot_score_list,
        'loot_score_mean':loot_score_mean_list,
        'character_loot_count':character_loot_count_list
    }
