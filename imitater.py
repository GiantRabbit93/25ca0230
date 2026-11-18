# python
from random import Random
from pathlib import Path
from time import sleep
# torch
import torch
from torch.multiprocessing import Process, Queue, Event, current_process
# project
from analyzer import worker as analyzer_worker
def worker(**kwargs):
    process = current_process()
    def message_log(message):
        kwargs['message_queue'].put(f'[imitater] pid={process.pid} {message}')
    message_log(f'starting trainer process')
    stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path('train').glob('episode-*.pth'))]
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
    episode_iter = ImitationEpisodeIterator()
    while not kwargs['stop'].is_set():
        episode = next(episode_iter)
        if episode is None:
            break
        stem = episode['stem']
        kwargs['output_episode_queue'].put(dict(
            worker_id=kwargs['worker_id'],
            stem=stem,
            state=episode['state'],
            action=episode['action'],
            elapsed=episode['elapsed']
        ))
        message_log(f'episode published stem={episode['stem']}')
    message_log(f'stopping trainer process')
if __name__ == '__main__':
    environment_episode_queue = Queue(maxsize=1)
    analyzed_episode_queue = Queue(maxsize=1)
    stop = Event()
    message_queue = Queue()
    imitater_process = Process(target=worker, kwargs=dict(
        worker_id=0,
        stop=stop,
        output_episode_queue=environment_episode_queue,
        message_queue=message_queue,
        device=torch.device('cuda')
    ))
    # analyzer
    analyzer_process = Process(target=analyzer_worker, kwargs=dict(
        input_episode_queue=environment_episode_queue,
        output_episode_queue=analyzed_episode_queue,
        device=torch.device('cuda'),
        log_dir=Path('log'),
        message_queue=message_queue
    ))
    try:
        imitater_process.start()
        analyzer_process.start()
        while True:
            while not analyzed_episode_queue.empty():
                analyzed_episode_queue.get()
            while not message_queue.empty():
                print(message_queue.get())
    finally:
        imitater_process.join()
        imitater_process.terminate()
        analyzer_process.join()
        analyzer_process.terminate()
