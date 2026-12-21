# python
from argparse import ArgumentParser
from pathlib import Path
from tkinter import Tk, Label
from PIL.ImageTk import PhotoImage
from time import sleep
from queue import Empty
from random import Random
from subprocess import check_output
# torch
import torch
from torchvision.transforms.functional import to_pil_image
from torch.multiprocessing import Queue, Lock, Value, Event, Process
# project
import maplestory
from models import builder_dict as model_builder_dict
from environment import worker as environemnt_worker
from analyzer import worker as analyzer_worker
from trainer import worker as trainer_worker
if __name__ == '__main__':
    available_device_list = ['cpu']
    default_device = 'cpu'
    if torch.cuda.is_available():
        available_device_list.append('cuda')
        default_device = 'cuda'
    torch.multiprocessing.set_start_method('spawn') #PyTorch初期化後のforkで子プロセスがデッドロックするのを避けるため、spawnを使う
    parser = ArgumentParser()
    parser.add_argument('model', choices=model_builder_dict, metavar='MODEL', help=f'Available models: {', '.join(model_builder_dict)}')
    parser.add_argument('--checkpoint_path', metavar='CHECKPOINT_PATH', type=Path)
    parser.add_argument('--environment_process_count', type=int, default=2)
    parser.add_argument('--episode_batches', type=int, default=2)
    parser.add_argument('--episode_steps', type=int, default=16)
    parser.add_argument('--checkpoint_interval', type=int, default=8192)
    parser.add_argument('--frozen_modules', choices=('encoder', 'actor', 'critic'), nargs='*', default=['encoder', 'actor'])
    parser.add_argument('--device', choices=available_device_list, default=default_device)
    args = parser.parse_args()
    if args.checkpoint_path is not None and not args.checkpoint_path.is_file():
        parser.error(f'checkpoint file not found: {args.checkpoint_path}')
    if not args.environment_process_count > 0:
        parser.error('environment_process_count must be positive')
    if not args.episode_batches > 0:
        parser.error('episode_batches must be positive')
    if not args.episode_steps > 0:
        parser.error('episode_steps must be positive')
    if not args.checkpoint_interval > 0:
        parser.error('checkpoint_interval must be positive')
    if not args.checkpoint_interval % args.episode_steps == 0:
        parser.error(f'episode_steps must divide {args.checkpoint_interval}')
    if set(args.frozen_modules) == {'encoder', 'actor', 'critic'}:
        parser.error('At least one module must remain trainable')
    if set(args.frozen_modules) == {'actor', 'critic'}:
        parser.error('At least one of actor or critic must remain trainable')
    commit_id = check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    short_commit_id = commit_id[:7]
    model_id = args.model
    model_builder = model_builder_dict[model_id]
    stop = Event()
    model = model_builder(maplestory.window.width, maplestory.window.height)
    if args.checkpoint_path is None:
        checkpoint_id = 'random'
    else:
        checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        checkpoint_id = '{}-{}x{}f{}-{}'.format(
            checkpoint['commit_id'][:7],
            checkpoint['episode_batches'],
            checkpoint['episode_steps'],
            ''.join([name[0] for name in ('encoder', 'actor', 'critic') if name in checkpoint['frozen_modules']]) or 'n',
            checkpoint['process_step']
        )
    episode_batches = args.episode_batches
    episode_steps = args.episode_steps
    checkpoint_interval = args.checkpoint_interval
    short_frozen_name = ''.join([name[0] for name in ('encoder', 'actor', 'critic') if name in args.frozen_modules]) or 'n'
    log_dir = Path(f'log/{short_commit_id}/train/{model_id}/{checkpoint_id}/b{episode_batches}x{episode_steps}f{short_frozen_name}/')
    checkpoint_dir = Path(f'checkpoint/{short_commit_id}/train/{model_id}/{checkpoint_id}/b{episode_batches}x{episode_steps}f{short_frozen_name}/')
    model_state_dict = {key: value.clone().share_memory_() for key, value in model.state_dict().items()}
    environment_episode_queue = Queue(maxsize=2)
    analyzed_episode_queue = Queue(maxsize=2)
    message_queue = Queue()
    model_state_lock = Lock()
    model_state_version = Value('f', 0)
    # environemnt
    environment_process_count = args.environment_process_count
    environment_process_list = list()
    environment_state_list = list()
    environment_state_ready_list = list()
    for worker_id in range(environment_process_count):
        state = torch.zeros(maplestory.window.height, maplestory.window.width, 3, dtype=torch.uint8).share_memory_()
        state_ready = Event()
        environment_process_list.append(Process(target=environemnt_worker, kwargs=dict(
            worker_id=worker_id + 1,
            device=args.device,
            stop=stop,
            state=state,
            state_ready=state_ready,
            model_builder=model_builder,
            model_state_dict=model_state_dict,
            model_state_version=model_state_version,
            model_state_lock=model_state_lock,
            output_episode_queue=environment_episode_queue,
            log_dir=log_dir,
            message_queue=message_queue
        )))
        environment_state_list.append(state)
        environment_state_ready_list.append(state_ready)
    # analyzer
    analyzer_process = Process(target=analyzer_worker, kwargs=dict(
        input_episode_queue=environment_episode_queue,
        output_episode_queue=analyzed_episode_queue,
        device=args.device,
        log_dir=log_dir,
        message_queue=message_queue
    ))
    # trainer
    trainer_process = Process(target=trainer_worker, kwargs=dict(
        commit_id=commit_id,
        device=args.device,
        episode_batches=episode_batches,
        episode_steps=episode_steps,
        checkpoint_interval=checkpoint_interval,
        frozen_modules=args.frozen_modules,
        model_builder=model_builder,
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        input_episode_queue=analyzed_episode_queue,
        log_dir=log_dir,
        message_queue=message_queue,
        checkpoint_dir=checkpoint_dir,
    ))
    try:
        [process.start() for process in environment_process_list]
        analyzer_process.start()
        trainer_process.start()
        # tkinter
        root = Tk()
        label = Label(root)
        label.pack()
        def update():
            # 画面
            environment_state_ready_list[0].wait()
            image = PhotoImage(to_pil_image(environment_state_list[0].permute(2, 0, 1)))
            label.config(image=image)
            label.image = image
            # 情報
            while True:
                try :
                    print(message_queue.get_nowait())
                except Empty:
                    break
            root.after(1, update)
        update()
        root.mainloop()
        stop.set()
    finally:
        # environment
        [process.join(5) for process in environment_process_list]
        [process.terminate() for process in environment_process_list if process.is_alive()]
        # analyzer
        analyzer_process.join(5)
        analyzer_process.terminate()
        # trainer
        trainer_process.join(5)
        trainer_process.terminate()
