# python
from random import Random
from pathlib import Path
from time import sleep
# torch
import torch
from torch.multiprocessing import Process, Queue, Event, current_process
# project
from analyzer import analyzed_to_reward, analysis
def worker(**kwargs):
    process = current_process()
    stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path('train').glob('episode-*.pth'))]
    message_log(f'len(stem_list)={len(stem_list)}')
    def message_log(message):
        kwargs['message_queue'].put(f'[imitater] pid={process.pid} {message}')
    def ImitationEpisodeIterator():
        rng = Random()
        remaining_stem_list = []
        while True:
            if len(remaining_stem_list) == 0:
                remaining_stem_list = rng.sample(stem_list, len(stem_list))
            stem = remaining_stem_list.pop()
            episode = torch.load(f'train/episode-{stem}.pth')
            yield dict(
                stem=stem,
                state=episode['state'],
                action=episode['action'],
                elapsed=episode['elapsed']
            )
    def main():
        message_log(f'starting trainer process')
        reward_dict = dict()
        for stem in stem_list:
            episode = torch.load(f'train/episode-{stem}.pth')
            analyzed = analysis(
                state=episode['state'],
                action=episode['action'],
                device=kwargs['device']
            )
            reward = analyzed_to_reward(analyzed)
            reward_dict[stem] = reward
            message_log(f'analyzed stem={stem}')
        episode_iter = ImitationEpisodeIterator()
        while not kwargs['stop'].is_set():
            # 模倣学習
            episode = next(episode_iter)
            kwargs['output_episode_queue'].put(dict(
                worker_id=-1,
                stem=episode['stem'],
                state=episode['state'],
                action=episode['action'],
                elapsed=episode['elapsed'],
                reward=reward_dict[episode['stem']]
            ))
            print(f'[imitation] episode published stem={episode['stem']}')
        message_log(f'stopping trainer process')
        sleep(10)
    main()
if __name__ == '__main__':
    environment_episode_queue = Queue()
    stop = Event()
    message_queue = Queue()
    imitater_process = Process(target=worker, kwargs=dict(
        stop=stop,
        output_episode_queue=environment_episode_queue,
        message_queue=message_queue
    ))
    try:
        imitater_process.start()
        while True:
            episode = environment_episode_queue.get()
            print(episode['stem'])
            while not message_queue.empty():
                print(message_queue.get())
    finally:
        imitater_process.join()
        imitater_process.terminate()
