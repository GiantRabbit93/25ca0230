# python
from asyncio import run, sleep, wait_for, Condition, Event as AsyncEvent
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
from models import dwcnn128
URL = (Path(__file__).parent / 'web/index.html').resolve().as_uri()
LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT = range(7)
ACTION = (LEFT, RIGHT, ATTACK, JUMP, PICKUP, POTION, TELEPORT)
KEY = {LEFT:'ArrowLeft', RIGHT:'ArrowRight', ATTACK:'Z', JUMP:'Control', PICKUP:'Shift', POTION:'A', TELEPORT:'F'}
LABEL = {LEFT:'LEFT', RIGHT:'RIGHT', ATTACK:'ATTACK', JUMP:'JUMP', PICKUP:'PICKUP', POTION:'POTION', TELEPORT:'TELEPORT'}
def worker(**kwargs):
    assert 'worker_id' in kwargs
    assert 'device' in kwargs
    assert 'stop' in kwargs
    assert 'state' in kwargs
    assert 'state_ready' in kwargs
    assert 'model_state_dict' in kwargs
    assert 'model_state_version' in kwargs
    assert 'model_state_lock' in kwargs
    assert 'output_episode_queue' in kwargs
    assert 'message_queue' in kwargs
    assert 'log_dir' in kwargs
    torch.set_num_threads(1)
    state = kwargs['state']
    process = current_process()
    model = dwcnn128(maplestory.window.width, maplestory.window.height).to(kwargs['device'])
    model_state_version = None
    page = None
    cdp_session = None
    async_state_ready = AsyncEvent()
    episode_count = 0
    def message_log(message):
        kwargs['message_queue'].put(f'[enviroment] pid={process.pid} {message}')
    async def character_from_town_to_outskirts():
        try:
            message_log('character_from_town_to_outskirts start')
            start = monotonic()
            last_direction = None
            while not kwargs['stop'].is_set():
                await wait_for_frame()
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
                if character_x and portal_x and abs(character_x - portal_x) < 50:
                    last_direction = None
                    await page.keyboard.up('ArrowLeft')
                    await page.keyboard.up('ArrowRight')
                    await page.keyboard.down('ArrowUp')
                    await sleep(.3)
                    await page.keyboard.up('ArrowUp')
                    await sleep(1)
                if monotonic() - start > 120:
                    raise TimeoutError
        finally:
            [await page.keyboard.up(key) for key in ('ArrowLeft', 'ArrowRight', 'ArrowUp')]
    async def to_welcome():
        tried_count = 0
        while not kwargs['stop'].is_set():
            try:
                message_log(f'waiting for welcome tried_count={tried_count}')
                await wait_for_frame(lambda: maplestory.welcome.is_current(state.to(kwargs['device'])), 3)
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
                    await wait_for_frame(lambda: maplestory.town.is_current(state.to(kwargs['device'])))
                    await character_from_town_to_outskirts()
                    step = 0
                    state_list = []
                    action_list = []
                    log_prob_list = []
                    elapsed_list = []
                    interval = .2
                    last = monotonic()
                    while not kwargs['stop'].is_set():
                        await wait_for_frame()
                        current_state = state.clone().to(kwargs['device'])
                        if step >= 250:
                            message_log('step limit reached')
                            break
                        elif maplestory.town.is_current(current_state):
                            message_log('character returned to town')
                            break
                        else:
                            with torch.no_grad():
                                state_features, hidden = model['encoder'](current_state[None, None], hidden)
                                dist = Independent(Bernoulli(logits=model['actor'](state_features)), 1)
                            action = dist.sample()[0, 0]
                            log_prob = dist.log_prob(action)[0, 0]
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
                        state_list.append(current_state.cpu())
                        action_list.append(action)
                        log_prob_list.append(log_prob)
                        elapsed_list.append(elapsed)
                    [await page.keyboard.up(key) for key in KEY.values()]
                    if step > 0 and not kwargs['stop'].is_set():
                        episode_count += 1
                        state_list.append(current_state.cpu())
                        episode_state = torch.stack(state_list).cpu()
                        episode_action = torch.stack(action_list).cpu()
                        episode_log_prob = torch.stack(log_prob_list).cpu()
                        episode_elapsed = torch.tensor(elapsed_list)
                        kwargs['output_episode_queue'].put(dict(
                            worker_id=kwargs['worker_id'],
                            stem=episode_stem,
                            state=episode_state,
                            action=episode_action,
                            log_prob=episode_log_prob,
                            elapsed=episode_elapsed
                        ))
                        #writer.add_scalar('environment/len(episode_state)', len(episode_state), episode_count)
                        message_log(f'episode published episode_stem={episode_stem} step={step:03d}')
                    else:
                        message_log(f'episode skipped episode_stem={episode_stem} step={step:03d}')
                    await page.evaluate('() => window.ruffle.reload()')
                except Exception as e:
                    message_log(e)
                    traceback.print_exc()
                    [await page.keyboard.up(key) for key in KEY.values()]
                    continue
    async def wait_for_frame(callback=None, timeout=60):
        start = monotonic()
        while not kwargs['stop'].is_set():
            if monotonic() - start > timeout:
                raise TimeoutError
            try:
                await wait_for(async_state_ready.wait(), timeout=min(start + timeout - monotonic(), 1))
            except TimeoutError:
                continue
            if callback is None:
                break
            elif callback():
                break
    async def on_screencast_frame(event):
        state[:] = pil_to_tensor(Image.open(BytesIO(b64decode(event['data'])))).permute(1, 2, 0)
        try:
            await cdp_session.send('Page.screencastFrameAck', dict(sessionId=event['sessionId']))
        except Exception as e:
            message_log(str(e))
        async_state_ready.set()
        async_state_ready.clear()
        kwargs['state_ready'].set()
        kwargs['state_ready'].clear()
    async def main():
        nonlocal cdp_session, page
        try:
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
        finally:
            message_log('worker stop')
            kwargs['output_episode_queue'].put(None)
    run(main())
if __name__ == '__main__':
    stop = Event()
    model = dwcnn128(maplestory.window.width, maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key, value in model.state_dict().items()}
    environment_episode_queue = Queue()
    message_queue = Queue()
    model_state_lock = Lock()
    model_state_version = Value('f', 0)
    log_dir = Path('log/environment')
    # environemnt
    environment_process_count = 2
    environment_process_list = list()
    environment_state_list = list()
    environment_state_ready_list = list()
    for worker_id in range(environment_process_count):
        state = torch.zeros(maplestory.window.height, maplestory.window.width, 3, dtype=torch.uint8).share_memory_()
        state_ready = Event()
        environment_process_list.append(Process(target=worker, kwargs=dict(
            worker_id=worker_id,
            device=torch.device('cpu'),
            stop=stop,
            state=state,
            state_ready=state_ready,
            model_state_dict=model_state_dict,
            model_state_version=model_state_version,
            model_state_lock=model_state_lock,
            output_episode_queue=environment_episode_queue,
            message_queue=message_queue,
            log_dir=log_dir
        )))
        environment_state_list.append(state)
        environment_state_ready_list.append(state_ready)
    try:
        [process.start() for process in environment_process_list]
        # tkinter
        def update():
            while not message_queue.empty():
                message = message_queue.get_nowait()
                print(message)
            environment_state_ready_list[0].wait()
            for i, label in enumerate(label_list):
                image = PhotoImage(to_pil_image(environment_state_list[i].permute(2, 0, 1)))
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
                '/Users/mac/Library/CloudStorage/GoogleDrive-chenxin230925@gmail.com/マイドライブ/MapleStory/checkpoint/dwcnn128/checkpoint-dwcnn128-s65536b8x64-65536.pth',
                weights_only=False,
                map_location=torch.device('cpu')
            )
            with model_state_lock:
                [model_state_dict[key].copy_(value) for key, value in checkpoint['state_dict'].items()]
                model_state_version.value = monotonic()
            print('[test] state_dict has been published')
        root.after(20*1000, publish)
        root.mainloop()
        stop.set()
    finally:
        [process.join(5) for process in environment_process_list]
        [process.terminate() for process in environment_process_list if process.is_alive()]
