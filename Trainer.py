# python
from pathlib import Path
from queue import Empty
from multiprocessing import Process, Event, current_process
from time import monotonic
# pytorch
import torch
from torch.optim import Adam
from torch.distributions import Bernoulli, Independent
from torch.nn.functional import mse_loss
from torch.nn.utils import clip_grad_norm_
# tensorboard
from torch.utils.tensorboard import SummaryWriter
# project
from models import dwcnn128_gru128
import maplestory
def EpisodeSequenceIterator(episode_iter, steps):
    assert steps > 0
    stem = None
    extracted = 0
    episode = None
    while True:
        remaining = steps
        stem_list = []
        step_list = []
        state_list = []
        next_state = None
        action_list = []
        reward_list = []
        done_list = []
        while remaining > 0:
            if episode is None or extracted >= len(episode['state']) - 1:
                try:
                    episode = next(episode_iter)
                except StopIteration:
                    yield None #エピソード終了
                    return
                if episode is None:
                    yield None #エピソード終了
                    return
                assert len(episode['state']) - 1 == len(episode['action']) == len(episode['reward']) == len(episode['done'])
                stem = episode['stem']
                extracted = 0
            extracting = min(remaining, len(episode['state']) - 1 - extracted)
            stem_list.append(stem)
            step_list.append((extracted, extracted + extracting))
            state_list.append(episode['state'][extracted:extracted + extracting])
            next_state = episode['state'][extracted + extracting]
            action_list.append(episode['action'][extracted:extracted + extracting])
            reward_list.append(episode['reward'][extracted:extracted + extracting])
            done_list.append(episode['done'][extracted:extracted + extracting])
            remaining -= extracting
            extracted += extracting
        yield dict(
            stem=stem_list,
            step=step_list,
            state=torch.cat(state_list),
            next_state=next_state,
            action=torch.cat(action_list),
            reward=torch.cat(reward_list),
            done=torch.cat(done_list)
        )
def EpisodeBatchIterator(episode_iter, batches, steps):
    sequence_iter_list = tuple([EpisodeSequenceIterator(episode_iter, steps) for _ in range(batches)])
    while True:
        stem_list = []
        step_list = []
        state_list = []
        next_state_list = []
        done_list = []
        action_list = []
        reward_list = []
        for sequence_iter in sequence_iter_list:
            sequence = next(sequence_iter)
            if sequence is None:
                yield None #エピソード終了
                return
            stem_list.append(sequence['stem'])
            step_list.append(sequence['step'])
            state_list.append(sequence['state'])
            next_state_list.append(sequence['next_state'])
            done_list.append(sequence['done'])
            action_list.append(sequence['action'])
            reward_list.append(sequence['reward'])
        yield dict(
            stem=stem_list,
            step=step_list,
            state=torch.stack(state_list),
            next_state=torch.stack(next_state_list),
            done=torch.stack(done_list),
            action=torch.stack(action_list),
            reward=torch.stack(reward_list)
        )
def generalized_advantage_estimate(discount_factor, decay_factor, value, next_value, reward, done):
    batches, steps = value.shape
    assert value.shape == reward.shape == done.shape
    continuation = done.logical_not()
    temporal_difference_target = reward + continuation*discount_factor*next_value
    temporal_difference_error = temporal_difference_target - value
    advantage = torch.zeros_like(temporal_difference_error)
    advantage[:, -1] = temporal_difference_error[:, -1]
    for t in reversed(range(steps - 1)):
        advantage[:, t] = (
            temporal_difference_error[:, t]
            + continuation[:, t]*discount_factor*decay_factor*advantage[:, t + 1]
        )
    return advantage
def proximal_actor_loss(clip_range, entropy_factor, advantage, log_prob, old_log_prob, entropy):
    ratio = (log_prob - old_log_prob).exp()
    unclipped_objective = ratio*advantage
    clipped_objective = ratio.clamp(1 - clip_range, 1 + clip_range)*advantage
    loss = (-torch.min(unclipped_objective, clipped_objective) - entropy_factor*entropy).mean()
    return loss
def worker(**kwargs):
    process = current_process()
    torch.set_num_threads(1)
    process_step = 0
    episode_batches = 4
    episode_steps = 32
    learning_rate = .000_01
    discount_factor = .99
    decay_factor = .5
    update_steps = 4
    clip_range = .2
    entropy_factor = .01
    actor_loss_factor = 1
    critic_loss_factor = .5
    max_grad_norm = 10
    # model
    model = dwcnn128_gru128(maplestory.window.width, maplestory.window.height).to(kwargs['device'])
    model.load_state_dict(kwargs['model_state_dict'])
    optimizer = Adam(model.parameters(), lr=learning_rate)
    def message_log(message):
        kwargs['message_queue'].put(f'[trainer] pid={process.pid} {message}')
    def EpisodeIterator():
        while not kwargs['stop'].is_set():
            start = monotonic()
            episode = kwargs['episode_queue'].get()
            if episode is None:
                yield None #エピソード終了
                break
            elapsed = monotonic() - start
            message_log(f'episode received stem={episode['stem']} elapsed={elapsed:.6f}')
            assert len(episode['state']) - 1 == len(episode['action']) == len(episode['elapsed'])
            assert len(episode['state']) > 1
            length = len(episode['state']) - 1
            stem = episode['stem']
            state = episode['state']
            action = episode['action'].float()
            reward = episode['reward']
            assert length == len(reward)
            done = torch.zeros(length, dtype=torch.bool)
            done[-1] = 1
            yield dict(stem=stem, state=state, action=action, reward=reward, done=done)
    def process_batch_episode(model, optimizer, episode, hidden):
        state = episode['state'].to(kwargs['device'])
        next_state = episode['next_state'].to(kwargs['device'])
        action = episode['action'].to(kwargs['device'])
        reward = episode['reward'].to(kwargs['device'])
        done = episode['done'].to(kwargs['device'])
        batches, steps = state.shape[:2]
        assert next_state.shape == (batches, *state.shape[2:])
        assert done.shape[:2] == (batches, steps)
        assert action.shape[:2] == (batches, steps)
        assert reward.shape[:2] == (batches, steps)
        # stateに終端状態が含まらないこと
        # next_stateは状態に応じて終端状態が含まる可能性があること
        # evaluate
        model.eval()
        with torch.no_grad():
            state_feature, final_hidden = model['encoder'](state, hidden, done)
            # critic
            next_state_feature, _ = model['encoder'](next_state.unsqueeze(1), final_hidden, None)
            full_state_value = model['critic'](torch.cat((state_feature, next_state_feature), 1)).squeeze(-1)
            predict_value = full_state_value[:, :-1]
            predict_next_value = full_state_value[:, 1:]
            advantage = generalized_advantage_estimate(
                discount_factor=discount_factor,
                decay_factor=decay_factor,
                value=predict_value,
                next_value=predict_next_value,
                reward=reward,
                done=done
            )
            advantage_var, advantage_mean = torch.var_mean(advantage, correction=0)
            normalized_advantage = (advantage - advantage_mean)/(advantage_var.sqrt() + 1e-8)
            target_value = predict_value + advantage
            # actor
            old_dist = Independent(Bernoulli(logits=model['actor'](state_feature)), 1)
            old_log_prob = old_dist.log_prob(action)
        # update
        model.train()
        actor_loss_history = []
        critic_loss_history = []
        entropy_history = []
        unclipped_grad_norm_history = []
        for _ in range(update_steps):
            state_feature, _ = model['encoder'](state, hidden, done)
            # critic
            value = model['critic'](state_feature).squeeze(-1)
            critic_loss = mse_loss(value, target_value)
            # actor
            dist = Independent(Bernoulli(logits=model['actor'](state_feature)), 1)
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            actor_loss = proximal_actor_loss(
                clip_range=clip_range,
                entropy_factor=entropy_factor,
                advantage=normalized_advantage,
                log_prob=log_prob,
                old_log_prob=old_log_prob,
                entropy=entropy
            )
            loss = actor_loss_factor*actor_loss + critic_loss_factor*critic_loss
            optimizer.zero_grad()
            loss.backward()
            unclipped_grad_norm = clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            # 歴史に保存
            actor_loss_history.append(actor_loss.detach().cpu().item())
            critic_loss_history.append(critic_loss.detach().cpu().item())
            entropy_history.append(entropy.mean().detach().cpu().item())
            unclipped_grad_norm_history.append(unclipped_grad_norm.detach().cpu().item())
        report = dict(
            actor_loss=actor_loss_history,
            critic_loss=critic_loss_history,
            entropy=entropy_history,
            unclipped_grad_norm=unclipped_grad_norm_history
        )
        # 隠れ状態を更新
        with torch.no_grad():
            _, final_hidden = model['encoder'](state, hidden, done)
        return report, final_hidden
    def resume():
        nonlocal process_step
        if not kwargs['checkpoint_path'].exists():
            message_log(f'checkpoint not found checkpoint_path={kwargs["checkpoint_path"]}')
            return 
        checkpoint = torch.load(
            kwargs['checkpoint_path'],
            weights_only=False,
            map_location=torch.device('cpu')
        )
        assert episode_batches == checkpoint['episode_batches']
        assert episode_steps == checkpoint['episode_steps']
        assert learning_rate == checkpoint['learning_rate']
        assert discount_factor == checkpoint['discount_factor']
        assert decay_factor == checkpoint['decay_factor']
        assert update_steps == checkpoint['update_steps']
        assert clip_range == checkpoint['clip_range']
        assert entropy_factor == checkpoint['entropy_factor']
        assert actor_loss_factor == checkpoint['actor_loss_factor']
        assert critic_loss_factor == checkpoint['critic_loss_factor']
        assert max_grad_norm == checkpoint['max_grad_norm']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])

        with kwargs['model_state_lock']:
            [kwargs['model_state_dict'][key].copy_(value) for key, value in model.state_dict().items()]
            kwargs['model_state_version'].value = monotonic()

        process_step = checkpoint['process_step']
        message_log(
            f'checkpoint resumed'
            +f' checkpoint_path={kwargs["checkpoint_path"]}'
            +f' process_step={process_step}'
        )
    def main():
        nonlocal process_step
        message_log(f'starting trainer process')
        resume()
        # episode
        episode_iter = EpisodeBatchIterator(EpisodeIterator(), episode_batches, episode_steps)
        with SummaryWriter(kwargs['log_dir']) as writer:
            hidden = None
            while not kwargs['stop'].is_set():
                episode = next(episode_iter)
                if episode is None:
                    message_log(f'episode is None, exiting worker')
                    break
                message_log(f'process_batch_episode start process_step={process_step}')
                report, hidden = process_batch_episode(
                    model=model,
                    optimizer=optimizer,
                    episode=episode,
                    hidden=hidden
                )
                message_log(
                    f'process_batch_episode success'
                    +' '+f'process_step={process_step}'
                    +' '+f'actor_loss_mean={sum(report["actor_loss"])/update_steps:.6f}'
                    +' '+f'critic_loss_mean={sum(report["critic_loss"])/update_steps:.6f}'
                    +' '+f'entropy_mean={sum(report["entropy"])/update_steps:.6f}'
                    +' '+f'unclipped_grad_norm_mean={sum(report["unclipped_grad_norm"])/update_steps:.6f}'
                )
                with kwargs['model_state_lock']:
                    [kwargs['model_state_dict'][key].copy_(value) for key, value in model.state_dict().items()]
                    kwargs['model_state_version'].value = monotonic()
                message_log(f'model_state_dict has been published process_step={process_step}')
                # tensorboard
                writer.add_scalar('reward_sum', episode['reward'].sum(), process_step)
                writer.add_scalar('actor_loss_mean', sum(report['actor_loss'])/update_steps, process_step)
                writer.add_scalar('critic_loss_mean', sum(report['critic_loss'])/update_steps, process_step)
                writer.add_scalar('entropy_mean', sum(report['entropy'])/update_steps, process_step)
                writer.add_scalar('unclipped_grad_norm_mean', sum(report['unclipped_grad_norm'])/update_steps, process_step)
                process_step += episode_steps
                # checkpoint
                if process_step % 4096 == 0:
                    kwargs['checkpoint_path'].parent.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        'episode_batches':episode_batches,
                        'episode_steps':episode_steps,
                        'process_step':process_step,
                        'learning_rate':learning_rate,
                        'discount_factor':discount_factor,
                        'decay_factor':decay_factor,
                        'update_steps':update_steps,
                        'clip_range':clip_range,
                        'entropy_factor':entropy_factor,
                        'actor_loss_factor':actor_loss_factor,
                        'critic_loss_factor':critic_loss_factor,
                        'max_grad_norm':max_grad_norm,
                        'optimizer':optimizer.state_dict(),
                        'state_dict':model.state_dict()
                    }, kwargs['checkpoint_path'])
        message_log(f'exiting worker')
    main()
class Trainer:
    def __init__(self, **kwargs):
        self.stop = Event()
        self.process = None
        self.model_state_dict = kwargs['model_state_dict']
        self.model_state_lock = kwargs['model_state_lock']
        self.model_state_version = kwargs['model_state_version']
        self.episode_queue = kwargs['episode_queue']
        self.message_queue = kwargs['message_queue']
        self.log_dir = kwargs['log_dir']
        self.checkpoint_path = kwargs['checkpoint_path']
        self.device = kwargs['device']
    def __enter__(self):
        self.start()
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.terminate()
    def start(self):
        self.process = Process(
            target=worker,
            kwargs=dict(
                stop=self.stop,
                model_state_dict=self.model_state_dict,
                model_state_lock=self.model_state_lock,
                model_state_version=self.model_state_version,
                episode_queue=self.episode_queue,
                message_queue=self.message_queue,
                log_dir=self.log_dir,
                checkpoint_path=self.checkpoint_path,
                device=self.device
            )
        )
        self.process.start()
    def terminate(self):
        self.stop.set()
        self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
if __name__ == "__main__":
    from collections import deque
    from torch.multiprocessing import Queue, Value, Lock
    from random import sample
    stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path('train/episode').glob('episode-*.pth'))]
    message_deque = deque(maxlen=20)
    model = dwcnn128_gru128(maplestory.window.width, height=maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key,value in model.state_dict().items()}
    model_state_version = Value('f', 0)
    model_state_lock = Lock()
    episode_queue = Queue()
    message_queue = Queue()
    trainer = Trainer(
        device=torch.device('cpu'),
        episode_queue=episode_queue,
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        message_queue=message_queue,
        log_dir=Path('log/trainer'),
        checkpoint_path=Path('checkpoint.pth'),
    )
    with trainer:
        step = 0
        while True:
            try:
                print(message_queue.get(timeout=1))
            except Empty:
                continue
            finally:
                step += 1
                if step % 10 == 0:
                    [stem] = sample(stem_list, 1)
                    episode = torch.load(f'train/episode/episode-{stem}.pth')
                    episode_queue.put(dict(
                        stem=stem,
                        state=episode['state'],
                        action=episode['action'],
                        elapsed=episode['elapsed']
                    ))
                    print(f'[test] episode_pushed length={len(episode["state"]) - 1}')
