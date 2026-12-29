# python
from pathlib import Path
from queue import Empty
from time import monotonic
# pytorch
import torch
from torch.optim import Adam
from torch.distributions import Bernoulli, Independent
from torch.nn.functional import smooth_l1_loss
from torch.nn.utils import clip_grad_norm_
from torch.multiprocessing import Process, Event, current_process
# tensorboard
from torch.utils.tensorboard import SummaryWriter
# project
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
        log_prob_list = []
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
            log_prob_list.append(episode['log_prob'][extracted:extracted + extracting])
            remaining -= extracting
            extracted += extracting
        yield dict(
            stem=stem_list,
            step=step_list,
            state=torch.cat(state_list),
            next_state=next_state,
            action=torch.cat(action_list),
            reward=torch.cat(reward_list),
            done=torch.cat(done_list),
            log_prob=torch.cat(log_prob_list)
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
        log_prob_list = []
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
            log_prob_list.append(sequence['log_prob'])
        yield dict(
            stem=stem_list,
            step=step_list,
            state=torch.stack(state_list),
            next_state=torch.stack(next_state_list),
            done=torch.stack(done_list),
            action=torch.stack(action_list),
            reward=torch.stack(reward_list),
            log_prob=torch.stack(log_prob_list)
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
    commit_id = kwargs['commit_id']
    episode_batches = kwargs['episode_batches']
    episode_steps = kwargs['episode_steps']
    checkpoint_interval = kwargs['checkpoint_interval']
    frozen_modules = set(kwargs['frozen_modules'])
    assert frozen_modules != {'encoder', 'actor', 'critic'}
    assert frozen_modules != {'actor', 'critic'}
    assert checkpoint_interval > 0
    assert checkpoint_interval % episode_steps == 0
    device = kwargs['device']
    model_id = kwargs['model_id']
    model_builder = kwargs['model_builder']
    model_state_lock = kwargs['model_state_lock']
    model_state_dict = kwargs['model_state_dict']
    model_state_version = kwargs['model_state_version']
    input_episode_queue = kwargs['input_episode_queue']
    message_queue = kwargs['message_queue']
    log_dir = kwargs['log_dir']
    checkpoint_dir = kwargs['checkpoint_dir']
    process_step = 0
    model_process_step = kwargs['model_process_step']
    learning_rate = .000_01
    discount_factor = .99
    decay_factor = .95
    update_steps = 2
    clip_range = .1
    entropy_factor = .001
    actor_loss_factor = 1 if 'actor' not in frozen_modules else 0
    critic_loss_factor = .5 if 'critic' not in frozen_modules else 0
    max_grad_norm = 1
    # model
    model = model_builder(maplestory.window.width, maplestory.window.height).to(device)
    [model[module].requires_grad_(False) for module in frozen_modules]
    model.load_state_dict(model_state_dict)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    def message_log(message):
        message_queue.put(f'[trainer] pid={process.pid} {message}')
    def EpisodeIterator():
        while True:
            start = monotonic()
            episode = input_episode_queue.get()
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
            log_prob = episode['log_prob']
            yield dict(stem=stem, state=state, action=action, reward=reward, done=done, log_prob=log_prob)
    def process_batch_episode(episode, hidden):
        state = episode['state'].to(device)
        next_state = episode['next_state'].to(device)
        action = episode['action'].to(device)
        reward = episode['reward'].to(device)
        done = episode['done'].to(device)
        old_log_prob = episode['log_prob'].to(device)
        batches, steps = state.shape[:2]
        assert next_state.shape == (batches, *state.shape[2:])
        assert done.shape[:2] == (batches, steps)
        assert action.shape[:2] == (batches, steps)
        assert reward.shape[:2] == (batches, steps)
        assert old_log_prob.shape == (batches, steps)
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
            #old_dist = Independent(Bernoulli(logits=model['actor'](state_feature)), 1)
            #old_log_prob = old_dist.log_prob(action)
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
            critic_loss = smooth_l1_loss(value, target_value)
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
        nonlocal process_step, model_process_step
        checkpoint_path = checkpoint_dir.joinpath('checkpoint.pth')
        if not checkpoint_path.exists():
            message_log(f'checkpoint not found checkpoint_path={checkpoint_path}')
            return 
        checkpoint = torch.load(
            checkpoint_path,
            weights_only=False,
            map_location=torch.device('cpu')
        )
        assert commit_id == checkpoint['commit_id']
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
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        with model_state_lock:
            [model_state_dict[key].copy_(value) for key, value in model.state_dict().items()]
            model_state_version.value = monotonic()

        process_step = checkpoint['process_step']
        model_process_step = checkpoint['model_process_step']
        message_log(
            f'checkpoint resumed'
            +f' checkpoint_path={checkpoint_path}'
            +f' process_step={process_step}'
            +f' model_process_step={model_process_step}'
        )
    def main():
        nonlocal process_step, model_process_step
        message_log(f'starting trainer process')
        resume()
        # episode
        episode_iter = EpisodeBatchIterator(EpisodeIterator(), episode_batches, episode_steps)
        with SummaryWriter(log_dir, purge_step=process_step) as writer:
            hidden = None
            while True:
                episode = next(episode_iter)
                if episode is None:
                    message_log(f'episode is None, exiting worker')
                    message_queue.put(None)
                    break
                message_log(f'process_batch_episode start process_step={process_step}')
                report, hidden = process_batch_episode(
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
                with model_state_lock:
                    [model_state_dict[key].copy_(value) for key, value in model.state_dict().items()]
                    model_state_version.value = monotonic()
                message_log(f'model_state_dict has been published process_step={process_step}')
                # tensorboard
                writer.add_scalar('trainer/reward_sum', episode['reward'].sum(), process_step)
                writer.add_scalar('trainer/actor_loss_mean', sum(report['actor_loss'])/update_steps, process_step)
                writer.add_scalar('trainer/critic_loss_mean', sum(report['critic_loss'])/update_steps, process_step)
                writer.add_scalar('trainer/entropy_mean', sum(report['entropy'])/update_steps, process_step)
                writer.add_scalar('trainer/unclipped_grad_norm_mean', sum(report['unclipped_grad_norm'])/update_steps, process_step)
                process_step += episode_steps
                model_process_step += episode_steps
                # checkpoint
                if process_step % checkpoint_interval == 0:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_path = checkpoint_dir.joinpath('checkpoint.pth')
                    checkpoint = dict(
                        task='train',
                        model_id=model_id,
                        commit_id=commit_id,
                        episode_batches=episode_batches,
                        episode_steps=episode_steps,
                        process_step=process_step,
                        model_process_step=model_process_step,
                        frozen_modules=frozen_modules,
                        learning_rate=learning_rate,
                        discount_factor=discount_factor,
                        decay_factor=decay_factor,
                        update_steps=update_steps,
                        clip_range=clip_range,
                        entropy_factor=entropy_factor,
                        actor_loss_factor=actor_loss_factor,
                        critic_loss_factor=critic_loss_factor,
                        max_grad_norm=max_grad_norm,
                        optimizer_state_dict=optimizer.state_dict(),
                        model_state_dict=model.state_dict()
                    )
                    torch.save(checkpoint, checkpoint_path)
                    checkpoint_step_path = checkpoint_dir.joinpath(f'checkpoint-{process_step}.pth')
                    torch.save(checkpoint, checkpoint_step_path)
    main()
if __name__ == '__main__':
    from collections import deque
    from subprocess import check_output
    from torch.multiprocessing import Queue, Value, Lock
    from models import dwcnn128 as model_builder
    commit_id = check_output(['git','rev-parse','--short','HEAD'], text=True).strip()
    stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path('episode/train').glob('episode-*.pth'))]
    model = model_builder(maplestory.window.width, height=maplestory.window.height)
    model_state_dict = {key: value.clone().share_memory_() for key,value in model.state_dict().items()}
    model_state_version = Value('f', 0)
    model_state_lock = Lock()
    analyzed_episode_queue = Queue(maxsize=4)
    message_queue = Queue()
    # trainer
    trainer_process = Process(target=worker, kwargs=dict(
        commit_id=commit_id,
        device=torch.device('cpu'),
        episode_batches=4,
        episode_steps=16,
        model_process_step=0,
        checkpoint_interval=4096,
        frozen_modules={'encoder', 'actor'},
        model_id='dwcnn128',
        model_builder=model_builder,
        model_state_dict=model_state_dict,
        model_state_lock=model_state_lock,
        model_state_version=model_state_version,
        input_episode_queue=analyzed_episode_queue,
        message_queue=message_queue,
        log_dir=Path('log/dummy'),
        checkpoint_dir=Path('checkpoint/dummy'),
    ))
    try:
        trainer_process.start()
        for stem in stem_list[:6]:
            episode = torch.load(f'episode/train/episode-{stem}.pth')
            dummy_reward = torch.randn(len(episode['action']))
            dummy_log_prob = torch.randn(len(episode['action']))
            analyzed_episode_queue.put(dict(
                stem=stem,
                state=episode['state'],
                action=episode['action'],
                elapsed=episode['elapsed'],
                log_prob=dummy_log_prob,
                reward=dummy_reward
            ))
        analyzed_episode_queue.put(None)
        while True:
            message = message_queue.get()
            if message is None:
                break
            print(message)
    finally:
        trainer_process.join(5)
        trainer_process.terminate()
