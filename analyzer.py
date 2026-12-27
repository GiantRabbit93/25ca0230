# python
from time import monotonic
from math import ceil
# torch
import torch
from torch.multiprocessing import current_process
# tensorboard
from torch.utils.tensorboard import SummaryWriter
# maplestory
from maplestory import character, money, equipment, head, town, damage, window
from const import LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT
def analyzed_to_reward(analyzed):
    cost = -1*torch.full((analyzed['length'], ), 0.0001)
    picked_loot = torch.tensor(analyzed['picked_loot'])
    potion_effected = torch.tensor(analyzed['potion_effecting']).gt(0).mul(.01)
    potion_wasted = -1*torch.tensor(analyzed['potion_effecting']).lt(0).mul(.01)
    attack_hit = torch.tensor(analyzed['attack_effecting']).gt(0).mul(.02)
    attack_miss = -1*torch.tensor(analyzed['attack_effecting']).lt(0).mul(.002)
    discovered = torch.tensor(analyzed['discovered_area_difference']).div(1000).clamp(0, 1).mul(.01)
    discovered[1:] = discovered.cumsum(0).clamp(max=.5).diff()
    teleported = torch.zeros(analyzed['length'])
    teleported[-1] = -1*int(analyzed['teleported'])*.5
    dead = torch.zeros(analyzed['length'])
    dead[-1] = -1*int(analyzed['dead'])
    detail = dict(
        cost=cost,
        picked_loot=picked_loot,
        potion_effected=potion_effected,
        potion_wasted=potion_wasted,
        attack_hit=attack_hit,
        attack_miss=attack_miss,
        discovered=discovered,
        teleported=teleported,
        dead=dead
    )
    reward = torch.zeros(analyzed['length'], dtype=torch.float)
    for value in detail.values():
        reward += value
    return reward, detail
def xyxy_center_distance(source_xyxy, target_xyxy):
    if len(source_xyxy) == 0 or len(target_xyxy) == 0:
        return None
    source_xy = source_xyxy[:, 0::2] + (source_xyxy[:, 2::2] - source_xyxy[:, 0::2])/2
    target_xy = target_xyxy[:, 0::2] + (target_xyxy[:, 2::2] - target_xyxy[:, 0::2])/2
    return torch.cdist(source_xy, target_xy)
def xyxy_interpolate(sequence):
    linspace = lambda start, end, num: [round(start + (end - start)/(num - 1)*t) for t in range(num)]
    sequence = sequence.copy()
    start_xyxy = None
    start = None #補間開始場所
    length = len(sequence)
    t = 0
    while t < length:
        if sequence[t] is not None and start is None:
            start_xyxy = sequence[t]
        elif sequence[t] is None and start is None:
            start = t
        elif sequence[t] is not None and start is not None and start_xyxy is not None:
            #print(start, t)
            assert sequence[start] is None
            end_xyxy = sequence[t]
            start_min_x, start_min_y, start_max_x, start_max_y = start_xyxy
            end_min_x, end_min_y, end_max_x, end_max_y = end_xyxy
            min_x = linspace(start_min_x, end_min_x, t - start + 2)[1:-1]
            min_y = linspace(start_min_y, end_min_y, t - start + 2)[1:-1]
            max_x = linspace(start_max_x, end_max_x, t - start + 2)[1:-1]
            max_y = linspace(start_max_y, end_max_y, t - start + 2)[1:-1]
            for i in range(t - start):
                sequence[start + i] = [min_x[i], min_y[i], max_x[i], max_y[i]]
            start = None
            start_xyxy = sequence[t]
        elif sequence[t] is not None and start is not None and start_xyxy is None:
            for i in range(t - start):
                sequence[start + i] = sequence[t].copy()
            start = None
            start_xyxy = sequence[t]
        t += 1
    return sequence
def analysis(state, action, device):
    length = len(state)
    character_xyxy_list = list()
    money_detected_list = list()
    equipment_detected_list = list()
    damage_count_list = list()
    for t in range(length):
        device_state = state[t].to(device)
        character_xyxy_list.append(character.find(device_state))
        money_detected_list.append(money.detect(device_state))
        equipment_detected_list.append(equipment.detect(device_state))
        damage_count_list.append(damage.count(device_state))
    interpolated_character_xyxy_list = [torch.tensor([xyxy] if xyxy is not None else [], dtype=torch.float) for xyxy in xyxy_interpolate(character_xyxy_list)]
    # 拾ったゴールド
    money_xyxy_list = []
    money_confidence_list = []
    equipment_xyxy_list = []
    equipment_confidence_list = []
    loot_xyxy_list = []
    loot_confidence_list = []
    for t in range(length):
        money_min_x, money_min_y, money_max_x, money_max_y, money_confidence, _ = money_detected_list[t]
        money_xyxy = torch.stack((money_min_x, money_min_y, money_max_x, money_max_y), -1).cpu()
        money_xyxy_list.append(money_xyxy)
        money_confidence_list.append(money_confidence)
        equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y, equipment_confidence, _ = equipment_detected_list[t]
        equipment_xyxy = torch.stack((equipment_min_x, equipment_min_y, equipment_max_x, equipment_max_y), -1).cpu()
        equipment_xyxy_list.append(equipment_xyxy)
        equipment_confidence_list.append(equipment_confidence)
        loot_xyxy_list.append(torch.cat((money_xyxy, equipment_xyxy)))
        loot_confidence_list.append(torch.cat((money_confidence, equipment_confidence)))
    loot_confidence_mean_list = [confidence.mean() if len(confidence) else 0 for confidence in loot_confidence_list]
    character_loot_count_list = []
    for t in range(length):
        if len(loot_xyxy_list[t]) > 0 and len(interpolated_character_xyxy_list[t]):
            character_loot_count_list.append(xyxy_center_distance(loot_xyxy_list[t], interpolated_character_xyxy_list[t]).lt(60).sum().item())
        else:
            character_loot_count_list.append(0)
    picked_loot_list = [0]*(length - 1)
    for t in range(1, length):
        if action[t - 1, PICKUP]:
            previous_loot = character_loot_count_list[t - 1]
            for current_loot_scope in range(3):
                if t + current_loot_scope >= length - 1:
                    break
                if action[t + current_loot_scope, PICKUP]:
                    break
            current_loot = torch.tensor(character_loot_count_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            current_loot_confidence = torch.tensor(loot_confidence_mean_list[t:min(length, t + current_loot_scope + 1)], dtype=torch.float)
            picked_loot = previous_loot - (current_loot*current_loot_confidence).mean().round().int().item()
            #print(t, previous_loot, current_loot, current_loot_confidence, (current_loot*current_loot_confidence).mean().round(), picked_loot)
            if picked_loot < 0:
                continue
            picked_loot_list[t - 1] += picked_loot
    # 動作した
    acted_list = action.sum(dim=1).greater(0).int().tolist()
    # 町に戻った
    in_town = town.is_current(device_state)
    # 死亡した
    dead = in_town and head.frail(device_state)
    # 転送した
    teleported = in_town and head.portal_scroll_empty(device_state)
    # 有効か、無駄な回復
    potion_effecting_list = list()
    for t in range(length - 1):
        potion_effecting = 0
        if action[t, POTION]:
            current_hp = head.hp(state[t])
            next_hp = head.hp(state[t + 1])
            if current_hp > .9:
                potion_effecting = -1
            elif next_hp <= current_hp:
                potion_effecting = 0
            elif next_hp > .9:
                potion_effecting = .5
            else:
                potion_effecting = 1
        potion_effecting_list.append(potion_effecting)
    # ポーションが使い切った
    empty_potion = head.potion_empty(device_state)
    # 有効か、無駄な攻撃
    attack_effecting_list = list()
    attack_effecting_scope = 4
    damage_count_per_monster = 3
    for t in range(length - 1):
        attack_effecting = 0
        if action[t, ATTACK]:
            effected_damage_sum = sum(damage_count_list[t+1:t+1+attack_effecting_scope])
            if effected_damage_sum > 0:
                attack_effecting = effected_damage_sum/attack_effecting_scope/damage_count_per_monster
            else:
                attack_effecting = -1
        attack_effecting_list.append(attack_effecting)
    # 有効か、無効な移動
    effected_moving_list = list()
    for t in range(length - 1):
        effected_moving = 0
        current_xyxy = interpolated_character_xyxy_list[t]
        next_xyxy = interpolated_character_xyxy_list[t + 1]
        if action[t, LEFT] and action[t, RIGHT]:
            effected_moving = -1
        elif len(current_xyxy) and len(next_xyxy):
            effected_moving = xyxy_center_distance(current_xyxy, next_xyxy).clamp(0, 25).div(25).item()
            if effected_moving == 0 and (action[t, LEFT] or action[t, RIGHT]):
                effected_moving = -1
        elif action[t, LEFT] or action[t, RIGHT]:
            effected_moving = 1
        effected_moving_list.append(effected_moving)
    # 発見した距離
    discovered_area_difference_list = list()
    discovered = torch.zeros(window.height, window.width, dtype=torch.bool)
    last_discovered = torch.zeros(window.height, window.width, dtype=torch.bool)
    for t in range(length):
        discovered_area_difference = 0
        if len(interpolated_character_xyxy_list[t]) > 0:
            min_x, min_y, max_x, max_y = interpolated_character_xyxy_list[t][0].int().cpu().tolist()
            discovered[min_y:max_y, min_x:max_x] = True
            discovered_area_difference = (discovered.sum() - last_discovered.sum()).item()
            last_discovered[:] = discovered
        if t > 0:
            discovered_area_difference_list.append(discovered_area_difference)
    # 帰還しよう最初のステップ
    if action[:, TELEPORT].any():
        first_teleporting_step = action[:, TELEPORT].int().argmax().item()
    else:
        first_teleporting_step = -1
    return dict(
        length=length - 1,
        acted=acted_list,
        in_town=in_town,
        dead=dead,
        teleported=teleported,
        picked_loot=picked_loot_list,
        potion_effecting=potion_effecting_list,
        empty_potion=empty_potion,
        attack_effecting=attack_effecting_list,
        effected_moving=effected_moving_list,
        discovered_area_difference=discovered_area_difference_list,
        first_teleporting_step=first_teleporting_step,
        detection=dict(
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
        )
    )
def worker(**kwargs):
    assert 'input_episode_queue' in kwargs
    assert 'output_episode_queue' in kwargs
    assert 'device' in kwargs
    assert 'log_dir' in kwargs
    assert 'message_queue' in kwargs
    process = current_process()
    def message_log(message):
        kwargs['message_queue'].put(f'[analyzer] pid={process.pid} {message}')
    def main():
        message_log(f'starting analyzer process')
        worker_steps_dict = dict()
        with SummaryWriter(f'{kwargs['log_dir']}') as writer:
            start = monotonic()
            while True:
                episode = kwargs['input_episode_queue'].get()
                if episode is None:
                    message_log(f'episode is None, exiting worker')
                    kwargs['message_queue'].put(None)
                    break
                elapsed = monotonic() - start
                start = monotonic()
                worker_id = episode['worker_id']
                worker_steps = worker_steps_dict.get(worker_id, 0)
                worker_steps_dict[worker_id] = worker_steps + 1
                message_log(f'episode received episode.stem={episode['stem']} episode.worker_id={episode['worker_id']} elapsed={elapsed:.6f}')

                analyzed = analysis(
                    state=episode['state'],
                    action=episode['action'],
                    device=kwargs['device']
                )
                state_len = len(episode['state'])
                picked_loot_sum = sum(analyzed['picked_loot'])
                attack_effecting_sum = sum(analyzed['attack_effecting'])
                effected_moving_sum = sum(analyzed['effected_moving'])
                discovered_area_difference_sum = sum(analyzed['discovered_area_difference'])
                potion_effecting_sum = sum(analyzed['potion_effecting'])
                message_log(
                    f'episode analyzed'
                    +' '+f'episode.worker_id={episode['worker_id']}'
                    +' '+f'episode.stem={episode['stem']}'
                    +' '+f'state_len={state_len}'
                    +' '+f'picked_loot_sum={picked_loot_sum}'
                    +' '+f'attack_effecting_sum={attack_effecting_sum}'
                    +' '+f'effected_moving_sum={effected_moving_sum}'
                    +' '+f'discovered_area_difference_sum={discovered_area_difference_sum}'
                    +' '+f'potion_effecting_sum={potion_effecting_sum}'
                    +' '+f'dead={analyzed['dead']}'
                    +' '+f'teleported={analyzed['teleported']}'
                )
                reward, reward_detail = analyzed_to_reward(analyzed)
                kwargs['output_episode_queue'].put(dict(
                    stem=episode['stem'],
                    state=episode['state'],
                    action=episode['action'],
                    log_prob=episode['log_prob'],
                    elapsed=episode['elapsed'],
                    reward=reward
                ))
                writer.add_scalars('analyzer/state_len', {str(worker_id):state_len}, worker_steps)
                writer.add_scalars('analyzer/picked_loot_sum', {str(worker_id):picked_loot_sum}, worker_steps)
                writer.add_scalars('analyzer/attack_effecting_sum', {str(worker_id):attack_effecting_sum}, worker_steps)
                writer.add_scalars('analyzer/effected_moving_sum', {str(worker_id):effected_moving_sum}, worker_steps)
                writer.add_scalars('analyzer/discovered_area_difference_sum', {str(worker_id):discovered_area_difference_sum}, worker_steps)
                writer.add_scalars('analyzer/potion_effecting_sum', {str(worker_id):potion_effecting_sum}, worker_steps)
                writer.add_scalars('analyzer/dead', {str(worker_id):analyzed['dead']}, worker_steps)
                writer.add_scalars('analyzer/teleported', {str(worker_id):analyzed['teleported']}, worker_steps)
                writer.add_scalars('analyzer/first_teleporting_step', {str(worker_id):analyzed['first_teleporting_step']}, worker_steps)
                for key, value in reward_detail.items():
                    writer.add_scalars(f'reward/{key}', {str(worker_id):value.sum()}, worker_steps)
        message_log(f'stopping analyzer process')
    main()
if __name__ == '__main__':
    # python
    from pathlib import Path
    # torch
    from torch.multiprocessing import Queue, Process
    torch.multiprocessing.set_start_method('spawn') #PyTorch初期化後のforkで子プロセスがデッドロックするのを避けるため、spawnを使う
    device = torch.device('cpu')
    environment_episode_queue = Queue()
    analyzed_episode_queue = Queue()
    message_queue = Queue()
    stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path('episode/train').glob('episode-*.pth'))]

    analyzer_process = Process(target=worker, kwargs=dict(
        input_episode_queue=environment_episode_queue,
        output_episode_queue=analyzed_episode_queue,
        device=device,
        log_dir=Path('log/dummy'),
        message_queue=message_queue
    ))
    try:
        analyzer_process.start()
        for stem in stem_list[:3]:
            episode_path = f'episode/train/episode-{stem}.pth'
            print(episode_path)
            episode = torch.load(episode_path)
            dummy_log_prob = torch.randn(len(episode['action']))
            environment_episode_queue.put(dict(
                worker_id=-1,
                stem=stem,
                state=episode['state'],
                action=episode['action'],
                log_prob=dummy_log_prob,
                elapsed=episode['elapsed']
            ))
            print(analyzed_episode_queue.get())
            while not message_queue.empty():
                print(message_queue.get())
        environment_episode_queue.put(None)
    finally:
        analyzer_process.join()
        analyzer_process.terminate()
