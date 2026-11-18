# python
from time import sleep, monotonic
# pytorch
import torch
# maplestory
from .. import town
from ..Enviroment import Enviroment
# maplestory/episode
from .EscapeListener import EscapeListener
def debug(debug_output, message):
    debug_output.clear_output(True)
    with debug_output:
        print(message)
def capture(device, debug_output, actor, length=None):
    interval = .2
    state_list = []
    action_list = []
    elapsed_list = []
    state = None
    with Enviroment(device, debug_output) as enviroment, EscapeListener() as escape_listener:
        enviroment.reset()
        t = 0
        while not escape_listener.escape:
            start = monotonic()
            state = enviroment.state()
            state_list.append(state)
            if town.is_current(state) or (length is not None and t >= length):
                return dict(
                    state=torch.stack(state_list),
                    action=torch.tensor(action_list),
                    elapsed=torch.tensor(elapsed_list)
                )
            else:
                action = actor.act(enviroment, state)
                action_list.append(action)
            elapsed = monotonic() - start
            elapsed_list.append(elapsed)
            sleep(max(0, interval - elapsed))
            t += 1
            debug(
                debug_output,
                f't={t} elapsed={elapsed:.4f} elapsed/interval={elapsed/interval:.4f}'
                +'\n'+('-'.join([Enviroment.LABEL[act] for act in Enviroment.ACTION if action[act]]))
                )
        else:
            debug(debug_output, '退出が要求された')
