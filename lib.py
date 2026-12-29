def short_frozen_name(frozen_modules):
    return ''.join([name[0] for name in ('encoder', 'actor', 'critic') if name in frozen_modules]) or 'n'
def checkpoint_name(checkpoint):
    return (
        f'{checkpoint['task']}'
        f'-{checkpoint['commit_id'][:7]}'
        f'-{checkpoint['episode_batches']}'
        f'x{checkpoint['episode_steps']}'
        f'f{short_frozen_name(checkpoint['frozen_modules'])}'
        f't{checkpoint['model_process_step']}'
    )
