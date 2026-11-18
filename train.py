# python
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
from models import dwcnn128
from environment import worker as environemnt_worker
from analyzer import worker as analyzer_worker
from trainer import worker as trainer_worker
from imitater import worker as imitater_worker
if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn') #PyTorch初期化後のforkで子プロセスがデッドロックするのを避けるため、spawnを使う
    stop = Event()
    model = dwcnn128(maplestory.window.width, maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key, value in model.state_dict().items()}
    environment_episode_queue = Queue(maxsize=2)
    analyzed_episode_queue = Queue(maxsize=2)
    message_queue = Queue()
    model_state_lock = Lock()
    model_state_version = Value('f', 0)
    commit_id = check_output(['git','rev-parse','--short','HEAD'], text=True).strip()
    # environemnt
    environment_process_count = 2
    environment_process_list = list()
    environment_state_list = list()
    environment_state_ready_list = list()
    for worker_id in range(environment_process_count):
        state = torch.zeros(maplestory.window.height, maplestory.window.width, 3, dtype=torch.uint8).share_memory_()
        state_ready = Event()
        environment_process_list.append(Process(target=environemnt_worker, kwargs=dict(
            worker_id=worker_id + 1,
            device=torch.device('cuda'),
            stop=stop,
            state=state,
            state_ready=state_ready,
            model_state_dict=model_state_dict,
            model_state_version=model_state_version,
            model_state_lock=model_state_lock,
            output_episode_queue=environment_episode_queue,
            log_dir=Path(f'log/{commit_id}'),
            message_queue=message_queue
        )))
        environment_state_list.append(state)
        environment_state_ready_list.append(state_ready)
    # analyzer
    analyzer_process = Process(target=analyzer_worker, kwargs=dict(
        input_episode_queue=environment_episode_queue,
        output_episode_queue=analyzed_episode_queue,
        device=torch.device('cuda'),
        log_dir=Path(f'log/{commit_id}'),
        message_queue=message_queue
    ))
    # trainer
    trainer_process = Process(target=trainer_worker, kwargs=dict(
        device=torch.device('cuda'),
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        input_episode_queue=analyzed_episode_queue,
        log_dir=Path(f'log/{commit_id}'),
        message_queue=message_queue,
        checkpoint_dir=Path(f'checkpoint/{commit_id}'),
    ))
    # imitater
    #imitater_process = Process(target=imitater_worker, kwargs=dict(
    #    worker_id=0,
    #    stop=stop,
    #    output_episode_queue=environment_episode_queue,
    #    message_queue=message_queue
    #))
    try:
        [process.start() for process in environment_process_list]
        analyzer_process.start()
        trainer_process.start()
        #imitater_process.start()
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
        # imitater
        #imitater_process.join(5)
        #imitater_process.terminate()
