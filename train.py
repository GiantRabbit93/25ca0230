# python
from pathlib import Path
from tkinter import Tk, Label
from PIL.ImageTk import PhotoImage
from time import sleep
from queue import Empty
# torch
import torch
from torchvision.transforms.functional import to_pil_image
from torch.multiprocessing import Queue, Lock, Value
# project
import maplestory
from models import dwcnn128_gru128
from Environment import Environment
from Trainer import Trainer
if __name__ == '__main__':
    model = dwcnn128_gru128(maplestory.window.width, maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key, value in model.state_dict().items()}
    episode_queue = Queue()
    message_queue = Queue()
    model_state_lock = Lock()
    model_state_version = Value('f', 0)
    log_dir = Path('log')
    environment = Environment(
        device=torch.device('cuda'),
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        episode_queue=episode_queue,
        message_queue=message_queue,
        process_count=4,
        log_dir=log_dir.joinpath('environment')
    )
    trainer = Trainer(
        device=torch.device('cuda'),
        episode_queue=episode_queue,
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        message_queue=message_queue,
        log_dir=log_dir.joinpath('trainer'),
        checkpoint_path=Path('checkpoint.pth'),
    )
    with environment, trainer:
        # tkinter
        root = Tk()
        label = Label(root)
        label.pack()
        def update():
            # 画面
            environment.state_ready_list[0].wait()
            image = PhotoImage(to_pil_image(environment.state_list[0].permute(2, 0, 1)))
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
