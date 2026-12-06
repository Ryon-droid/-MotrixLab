"""Install a supplied go1_waypoint package; bundled task is an authorized reconstruction."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path, help='Directory containing cfg.py, env.py, logic.py and __init__.py')
    parser.add_argument('--ppo-config', type=Path, help='Matching rslrl.ppo.yaml')
    args = parser.parse_args()
    package = args.package.resolve()
    for name in ('cfg.py', 'env.py', 'logic.py', '__init__.py'):
        if not (package / name).is_file():
            parser.error(f'Missing package file: {package / name}')
    target = ROOT / 'source/motrix_envs/src/motrix_envs/locomotion/go1_waypoint'
    if target.exists():
        parser.error(f'Preserving existing package: {target}')
    shutil.copytree(package, target)
    init = target.parent / '__init__.py'
    text = init.read_text()
    if 'from . import go1_waypoint' not in text:
        init.write_text(text + '\nfrom . import go1_waypoint  # noqa: F401\n')
    if args.ppo_config:
        config = ROOT / 'source/configs/task/go1-waypoint-flat/rslrl.ppo.yaml'
        config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.ppo_config, config)
    print(f'Installed supplied package: {target}')


if __name__ == '__main__':
    main()
