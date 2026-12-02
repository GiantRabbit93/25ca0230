# python
from asyncio import run, sleep, Condition
from pathlib import Path
from io import BytesIO
from base64 import b64decode
from tkinter import Tk, Label
from PIL import Image
from PIL.ImageTk import PhotoImage
from time import monotonic
from datetime import datetime
import traceback
# pytorch
import torch
from torch.distributions import Bernoulli, Independent
from torch.multiprocessing import Process, Event, Queue, Value, Lock, current_process
# torchvision
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
# tensorboard
from torch.utils.tensorboard import SummaryWriter
# playwright
from playwright.async_api import async_playwright
# maplestory
import maplestory
# models
from models import dwcnn128_gru128
URL = (Path(__file__).parent / 'web/index.html').resolve().as_uri()
LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT = range(7)
ACTION = (LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT)
KEY = {LEFT:'ArrowLeft', RIGHT:'ArrowRight', ATTACK:'Z', JUMP:'Control', PICKUP:'Shift', POTION:'A', TELEPORT:'F'}
LABEL = {LEFT:'LEFT', RIGHT:'RIGHT', ATTACK:'ATTACK', JUMP:'JUMP', PICKUP:'PICKUP', POTION:'POTION', TELEPORT:'TELEPORT'}
def worker(**kwargs):
    torch.set_num_threads(1)
    state = kwargs['state']
    process = current_process()
    model = dwcnn128_gru128(maplestory.window.width, maplestory.window.height).to(kwargs['device'])
    model_state_version = None
    page = None
    cdp_session = None
    condition = Condition()
    episode_count = 0
    def message_log(message):
        kwargs['message_queue'].put(f'[enviroment] pid={process.pid} {message}')
    async def character_from_town_to_outskirts():
        message_log('character_from_town_to_outskirts start')
        last_direction = None
        while not kwargs['stop'].is_set():
            async with condition: await condition.wait()
            device_state = state.to(kwargs['device'])
            if maplestory.outskirts.is_current(device_state):
                message_log('character_from_town_to_outskirts success')
                break
            character_x = 0
            portal_x = 0
            character_xyxy = maplestory.character.find(device_state)
            if character_xyxy is not None:
                character_x = character_xyxy[0] + (character_xyxy[2] - character_xyxy[0])/2
            portal_xyxy = maplestory.portal.find(device_state)
            if portal_xyxy is not None:
                portal_x = portal_xyxy[0] + (portal_xyxy[2] - portal_xyxy[0])/2
            if not portal_x or portal_x >= character_x:
                direction = 'ArrowRight'
            else:
                direction = 'ArrowLeft'
            if direction != last_direction:
                if last_direction is not None:
                    await page.keyboard.up(last_direction)
                await page.keyboard.down(direction)
                last_direction = direction
            if abs(character_x - portal_x) < 50:
                await page.keyboard.up('ArrowLeft')
                await page.keyboard.up('ArrowRight')
                await page.keyboard.down('ArrowUp')
                await sleep(.3)
                await page.keyboard.up('ArrowUp')
                await sleep(1)
    async def to_welcome():
        tried_count = 0
        while not kwargs['stop'].is_set():
            try:
                message_log(f'waiting for welcome tried_count={tried_count}')
                await wait_for(lambda: maplestory.welcome.is_current(state.to(kwargs['device'])), 3)
                await page.mouse.click(0, 0)
                break
            except:
                await page.mouse.click(0, 0)
                tried_count += 1
            if tried_count > 5:
                await page.reload()
                tried_count = 0
    async def actor():
        nonlocal model_state_version, episode_count
        with SummaryWriter(f'{kwargs['log_dir']}/worker-{kwargs['worker_id']}') as writer:
            while not kwargs['stop'].is_set():
                try :
                    with kwargs['model_state_lock']:
                        if kwargs['model_state_version'].value != model_state_version:
                            model.load_state_dict(kwargs['model_state_dict'])
                            model_state_version = kwargs['model_state_version'].value
                            message_log('model updated')
                    episode_stem = datetime.now().strftime('%Y%m%d%H%M%S')
                    hidden = None
                    await to_welcome()
                    await page.mouse.click(*maplestory.welcome.play_button)
                    await wait_for(lambda: maplestory.town.is_current(state.to(kwargs['device'])))
                    await character_from_town_to_outskirts()
                    step = 0
                    state_list = []
                    action_list = []
                    elapsed_list = []
                    interval = .2
                    last = monotonic()
                    while not kwargs['stop'].is_set():
                        async with condition: await condition.wait()
                        device_state = state.to(kwargs['device'])
                        if step >= 250:
                            message_log('step limit reached')
                            break
                        elif maplestory.town.is_current(device_state):
                            message_log('character returned to town')
                            break
                        else:
                            with torch.no_grad():
                                state_features, hidden = model['encoder'](device_state[None, None], hidden)
                                dist = Independent(Bernoulli(logits=model['actor'](state_features)), 1)
                            action = dist.sample()[0, 0]
                            for act in ACTION:
                                key = KEY[act]
                                press = action[act]
                                if press:
                                    await page.keyboard.down(key)
                                else:
                                    await page.keyboard.up(key)
                                if press and act in (POTION, TELEPORT):
                                    await sleep(.1)
                                    await page.keyboard.up(key)
                        elapsed = monotonic() - last
                        if step % 20 == 0:
                            message_log(f'step={step:03d} elapsed={elapsed:.2f} elapsed/interval={elapsed/interval:.2f} action={'-'.join([LABEL[act] for act in ACTION if action[act]])}')
                        await sleep(max(0, interval - elapsed))
                        last = monotonic()
                        step += 1
                        state_list.append(state.clone())
                        action_list.append(action)
                        elapsed_list.append(elapsed)
                    [await page.keyboard.up(key) for key in KEY.values()]
                    if step > 0:
                        episode_count += 1
                        state_list.append(state.clone())
                        episode_state = torch.stack(state_list)
                        episode_action = torch.stack(action_list)
                        episode_elapsed = torch.tensor(elapsed_list)
                        analyzed = maplestory.episode.analysis(dict(
                            state=episode_state.to(kwargs['device']),
                            action=episode_action
                        ))
                        sum_picked_loot = sum(analyzed['picked_loot'])
                        sum_damage_count = sum(analyzed['damage_count'])
                        message_log(
                            f'episode analyzed episode_stem={episode_stem}'
                            +' '+f'len(episode_state)={len(episode_state)}'
                            +' '+f'sum_picked_loot={sum_picked_loot}'
                            +' '+f'sum_damage_count={sum_damage_count}'
                            +' '+f'dead={analyzed['dead']}'
                            +' '+f'teleported={analyzed['teleported']}'
                        )
                        episode_reward = torch.zeros(step, dtype=torch.float)
                        episode_reward += torch.tensor(analyzed['picked_loot'])
                        episode_reward += torch.tensor(analyzed['damage_count'][1:]).clamp(0, 1)
                        episode_reward += .01
                        if sum_picked_loot == 0: episode_reward[-1] -= 1
                        if sum_damage_count == 0: episode_reward[-1] -= 1
                        if analyzed['teleported']: episode_reward[-1] -= 1
                        if analyzed['dead']: episode_reward[-1] -= 1
                        kwargs['episode_queue'].put(dict(
                            stem=episode_stem,
                            state=episode_state,
                            action=episode_action,
                            elapsed=episode_elapsed,
                            reward=episode_reward
                        ))
                        writer.add_scalar('len(episode_state)', len(episode_state), episode_count)
                        writer.add_scalar('sum_picked_loot', sum_picked_loot, episode_count)
                        writer.add_scalar('sum_damage_count', sum_damage_count, episode_count)
                        writer.add_scalar('dead', analyzed['dead'], episode_count)
                        writer.add_scalar('teleported', analyzed['teleported'], episode_count)
                        message_log(f'episode published episode_stem={episode_stem} step={step:03d}')
                    else:
                        message_log(f'episode skipped episode_stem={episode_stem} step={step:03d}')
                    await page.evaluate('() => window.ruffle.reload()')
                except RuntimeError as e:
                    message_log(e)
                    traceback.print_exc()
                    continue
    async def wait_for(callback, timeout=60):
        start = monotonic()
        while not kwargs['stop'].is_set():
            async with condition: await condition.wait()
            if callback():
                return True
            elif monotonic() - start > timeout:
                raise RuntimeError('timeout')
    async def on_screencast_frame(event):
        async with condition:
            state[:] = pil_to_tensor(Image.open(BytesIO(b64decode(event['data'])))).permute(1, 2, 0)
            condition.notify_all()
        await cdp_session.send('Page.screencastFrameAck', dict(sessionId=event['sessionId']))
        kwargs['state_ready'].set()
        kwargs['state_ready'].clear()
    async def main():
        nonlocal cdp_session, page
        message_log('worker started')
        async with async_playwright() as playwright:
            async with await playwright.chromium.launch(
                headless=True,
                args=[
                    '--allow-file-access-from-files',
                    '--autoplay-policy=no-user-gesture-required'
                ]
            ) as browser:
                page = await browser.new_page(
                    viewport=dict(width=maplestory.window.width, height=maplestory.window.height),
                    device_scale_factor=1
                )
                await page.goto(URL)
                cdp_session = await page.context.new_cdp_session(page)
                cdp_session.on('Page.screencastFrame', on_screencast_frame)
                await cdp_session.send('Page.startScreencast', dict(
                    everyNthFrame=1,
                    format='png',
                    maxFramesInFlight=1,
                    quality=100,
                    sendLastFrame=True
                ))
                await actor()
                await cdp_session.send('Page.stopScreencast')
        message_log('workerstop')
    run(main())
class Environment:
    def __init__(self, **kwargs):
        self.device = kwargs['device']
        self.stop = Event()
        self.process_count = kwargs['process_count']
        self.process_list = list()
        self.state_list = list()
        self.state_ready_list = list()
        self.episode_queue = kwargs['episode_queue']
        self.model_state_dict = kwargs['model_state_dict']
        self.model_state_version = kwargs['model_state_version']
        self.model_state_lock = kwargs['model_state_lock']
        self.message_queue = kwargs['message_queue']
        self.log_dir = kwargs['log_dir']
    def __enter__(self):
        self.start()
    def __exit__(self, exc_type, exc, tb):
        self.terminate()
    def start(self):
        for worker_id in range(self.process_count):
            state = torch.zeros(maplestory.window.height, maplestory.window.width, 3, dtype=torch.uint8).share_memory_()
            state_ready = Event()
            self.process_list.append(Process(target=worker, kwargs=dict(
                worker_id=worker_id,
                device=self.device,
                stop=self.stop,
                state=state,
                state_ready=state_ready,
                episode_queue=self.episode_queue,
                model_state_dict=self.model_state_dict,
                model_state_version=self.model_state_version,
                model_state_lock=self.model_state_lock,
                message_queue=self.message_queue,
                log_dir=self.log_dir
            )))
            self.state_list.append(state)
            self.state_ready_list.append(state_ready)
        [process.start() for process in self.process_list]
    def terminate(self):
        self.stop.set()
        [process.join(5) for process in self.process_list]
        for process in self.process_list:
            if process.is_alive():
                process.terminate()
                process.join()
if __name__ == '__main__':
    model = dwcnn128_gru128(maplestory.window.width, maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key, value in model.state_dict().items()}
    episode_queue = Queue()
    message_queue = Queue()
    model_state_lock = Lock()
    model_state_version = Value('f', 0)
    log_dir = Path('log/environment')
    environment = Environment(
        device=torch.device('cpu'),
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        episode_queue=episode_queue,
        message_queue=message_queue,
        process_count=2,
        log_dir=log_dir
    )
    with environment:
        # tkinter
        def update():
            while not message_queue.empty():
                message = message_queue.get_nowait()
                print(message)
            environment.state_ready_list[0].wait()
            for i, label in enumerate(label_list):
                image = PhotoImage(to_pil_image(environment.state_list[i].permute(2, 0, 1)))
                label.config(image=image)
                label.image = image
            root.after(int(1/60*1000), update)
        root = Tk()
        label_list = list()
        for i in range(2):
            label = Label(root)
            label.grid(row=0, column=i)
            label_list.append(label)
        update()
        def publish():
            checkpoint = torch.load(
                '/Users/mac/Library/CloudStorage/GoogleDrive-chenxin230925@gmail.com/マイドライブ/MapleStory/checkpoint/dwcnn128_gru128/checkpoint-dwcnn128_gru128-s65536b8x64-65536.pth',
                weights_only=False,
                map_location=torch.device('cpu')
            )
            with model_state_lock:
                [model_state_dict[key].copy_(value) for key, value in checkpoint['state_dict'].items()]
                model_state_version.value = monotonic()
            print('[test] state_dict has been published')
        root.after(20*1000, publish)
        root.mainloop()
