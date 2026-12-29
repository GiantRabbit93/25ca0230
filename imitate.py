# python
from pathlib import Path
from random import Random
# pytorch
import torch
from torch.optim import Adam
from torch.distributions import Bernoulli, Independent
from torch.nn.functional import mse_loss
from torch.nn.utils import clip_grad_norm_, get_total_norm
# tensorboard
from torch.utils.tensorboard import SummaryWriter
# project
from maplestory import window
from analyzer import analysis, analyzed_to_reward
from trainer import EpisodeBatchIterator, generalized_advantage_estimate
from lib import short_frozen_name, checkpoint_name
def worker(**kwargs):
    model_seed = 0
    episode_seed = 0
    commit_id = kwargs['commit_id']
    episode_batches = kwargs['episode_batches']
    episode_steps = kwargs['episode_steps']
    process_steps = kwargs['process_steps']
    checkpoint_interval = kwargs['checkpoint_interval']
    frozen_modules = set(kwargs['frozen_modules'])
    assert frozen_modules != {'encoder', 'actor', 'critic'}
    assert checkpoint_interval > 0
    assert checkpoint_interval % episode_steps == 0
    assert process_steps % episode_steps == 0
    device = kwargs['device']
    episode_dir = kwargs['episode_dir']
    reward_dir =  kwargs['reward_dir']
    log_dir = kwargs['log_dir']
    checkpoint_dir = kwargs['checkpoint_dir']
    model_builder_dict = kwargs['model_builder_dict']
    resume_checkpoint_dict = kwargs['resume_checkpoint_dict'] or dict()
    learning_rate = .000_01
    discount_factor = .99
    decay_factor = 1
    entropy_factor = .1
    actor_loss_factor = 1
    critic_loss_factor = .5 if 'critic' not in frozen_modules else 0
    max_grad_norm = 10
    def EpisodeIterator(group, rng):
        remaining_stem_list = []
        while True:
            if len(remaining_stem_list) == 0:
                stem_list = [path.stem.replace(r'episode-', '', 1) for path in sorted(Path(f'{episode_dir}/{group}').glob('episode-*.pth'))]
                assert len(stem_list) > 0
                remaining_stem_list = rng.sample(stem_list, len(stem_list))
            stem = remaining_stem_list.pop()
            episode_path = Path(f'{episode_dir}/{group}/episode-{stem}.pth')
            reward_path = Path(f'{reward_dir}/{group}/reward-{stem}.pth')
            episode = torch.load(episode_path)
            length = len(episode['state']) - 1
            assert length > 0
            state = episode['state']
            done = torch.zeros(length, dtype=torch.bool)
            done[-1] = 1
            action = episode['action'].float()
            if reward_path.exists():
                reward = torch.load(reward_path)
            else:
                reward, _ = analyzed_to_reward(analysis(
                    state=episode['state'],
                    action=episode['action'],
                    device=device
                ))
                reward_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(reward, reward_path)
            assert len(episode['state']) - 1 == len(episode['action']) == len(reward)
            dummy_log_prob = torch.ones(length)
            yield dict(
                stem=stem,
                state=state,
                done=done,
                action=action,
                reward=reward,
                log_prob=dummy_log_prob
            )
    def process_batch_episode(episode, hidden, train):
        state = episode['state'].to(device)
        next_state = episode['next_state'].to(device)
        action = episode['action'].to(device)
        reward = episode['reward'].to(device)
        done = episode['done'].to(device)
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
            target_value = predict_value + advantage
        # update
        model.train()
        state_feature, _ = model['encoder'](state, hidden, done)
        # critic
        value = model['critic'](state_feature).squeeze(-1)
        critic_loss = mse_loss(value, target_value)
        # actor
        dist = Independent(Bernoulli(logits=model['actor'](state_feature)), 1)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        actor_loss = (-log_prob - entropy_factor*entropy).mean()
        loss = actor_loss_factor*actor_loss + critic_loss_factor*critic_loss
        optimizer.zero_grad()
        loss.backward()
        if train:
            unclipped_grad_norm = clip_grad_norm_(parameters, max_grad_norm)
            optimizer.step()
        else:
            parameters_grad = [p.grad for p in parameters if p.grad is not None]
            unclipped_grad_norm = get_total_norm(parameters_grad)
        report = dict(
            actor_loss=actor_loss.detach().cpu().item(),
            critic_loss=critic_loss.detach().cpu().item(),
            entropy=entropy.mean().detach().cpu().item(),
            unclipped_grad_norm=unclipped_grad_norm.detach().cpu().item()
        )
        # 隠れ状態を更新
        if train:
            with torch.no_grad():
                _, final_hidden = model['encoder'](state, hidden, done)
        return report, final_hidden
    for model_id, builder in model_builder_dict.items():
        # episode
        train_episode_iter = EpisodeIterator('train', Random(episode_seed))
        train_batch_episode_iter = EpisodeBatchIterator(train_episode_iter, episode_batches, episode_steps)
        evaluate_episode_iter = EpisodeIterator('evaluate', Random(episode_seed))
        evaluate_batch_episode_iter = EpisodeBatchIterator(evaluate_episode_iter, episode_batches, episode_steps)
        # model
        torch.manual_seed(model_seed)
        model = builder(window.width, window.height).to(device)
        [model[module].requires_grad_(False) for module in frozen_modules]
        parameters = list(model.parameters())
        if not parameters:
            print(f'Skip {model_id}: no trainable parameters')
            continue
        optimizer = Adam(parameters, lr=learning_rate)
        # 実験状態
        process_step = 0
        model_process_step = 0
        train_hidden = None
        evaluate_hidden = None
        start_name = 'initial'
        if resume_checkpoint_dict.get(model_id) is not None:
            resume_checkpoint = torch.load(resume_checkpoint_dict[model_id], map_location=device)
            assert resume_checkpoint['model_id'] == model_id
            model.load_state_dict(resume_checkpoint['model_state_dict'])
            optimizer.load_state_dict(resume_checkpoint['optimizer_state_dict'])
            start_name = checkpoint_name(resume_checkpoint)
            model_process_step = resume_checkpoint['model_process_step']
        # 実験名
        experiment_name = f'b{episode_batches}x{episode_steps}t{process_steps}f{short_frozen_name(frozen_modules)}'
        log_path = f'{log_dir}/{model_id}/{start_name}/{experiment_name}'
        print(log_path)
        with SummaryWriter(log_path) as writer:
            while process_step < process_steps:
                # train
                train_episode = next(train_batch_episode_iter)
                train_report, train_hidden = process_batch_episode(
                    episode=train_episode,
                    hidden=train_hidden,
                    train=True
                )
                writer.add_scalar('train/actor_loss', train_report['actor_loss'], process_step)
                writer.add_scalar('train/critic_loss', train_report['critic_loss'], process_step)
                writer.add_scalar('train/entropy', train_report['entropy'], process_step)
                writer.add_scalar('train/unclipped_grad_norm', train_report['unclipped_grad_norm'], process_step)
                # evaluate
                evaluate_episode = next(evaluate_batch_episode_iter)
                evaluate_report, evaluate_hidden = process_batch_episode(
                    episode=evaluate_episode,
                    hidden=evaluate_hidden,
                    train=False
                )
                writer.add_scalar('evaluate/actor_loss', evaluate_report['actor_loss'], process_step)
                writer.add_scalar('evaluate/critic_loss', evaluate_report['critic_loss'], process_step)
                writer.add_scalar('evaluate/entropy', evaluate_report['entropy'], process_step)
                writer.add_scalar('evaluate/unclipped_grad_norm', evaluate_report['unclipped_grad_norm'], process_step)
                writer.add_scalar('memory/allocated', torch.cuda.memory_allocated(), process_step)
                writer.add_scalar('memory/reserved', torch.cuda.memory_reserved(), process_step)
                process_step += episode_steps
                model_process_step += episode_steps
                # プロット
                print(
                    f'model_id={model_id}'
                    +' '+f'process_step={process_step:05d}'
                    +' '+f'evaluate/actor_loss={evaluate_report['actor_loss']:.4f}'
                )
                if process_step % checkpoint_interval == 0 or process_step == process_steps:
                    checkpoint_path = Path(f'{checkpoint_dir}/{model_id}/{start_name}/{experiment_name}/checkpoint-{process_step}.pth')
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(
                        task='imitate',
                        commit_id=commit_id,
                        model_id=model_id,
                        model_seed=model_seed,
                        episode_seed=episode_seed,
                        episode_batches=episode_batches,
                        episode_steps=episode_steps,
                        process_steps=process_steps,
                        process_step=process_step,
                        model_process_step=model_process_step,
                        frozen_modules=frozen_modules,
                        learning_rate=learning_rate,
                        discount_factor=discount_factor,
                        decay_factor=decay_factor,
                        entropy_factor=entropy_factor,
                        actor_loss_factor=actor_loss_factor,
                        critic_loss_factor=critic_loss_factor,
                        max_grad_norm=max_grad_norm,
                        optimizer_state_dict=optimizer.state_dict(),
                        model_state_dict=model.state_dict()
                    ), checkpoint_path)
if __name__ == '__main__':
    import models
    from subprocess import check_output
    commit_id = check_output(['git','rev-parse','HEAD'], text=True).strip()
    short_commit_id = commit_id[:7]
    worker(
        commit_id=commit_id,
        episode_batches=2,
        episode_steps=64,
        process_steps=65536,
        checkpoint_interval=8192,
        frozen_modules={'critic'},
        device=torch.device('cpu'),
        episode_dir=Path('episode'),
        reward_dir=Path(f'reward/{short_commit_id}'),
        log_dir=Path(f'log/{short_commit_id}/imitate'),
        checkpoint_dir=Path(f'checkpoint/{short_commit_id}/imitate'),
        model_builder_dict=models.builder_dict,
        resume_checkpoint_dict=None
    )
