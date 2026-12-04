import argparse
import json
import os
from pathlib import Path

import torch

from src.exp.exp_MTS_forecasting import exp_MTS_forecasting
from src.utils.tools import seed_everything


ROOT = Path(__file__).resolve().parent
REGIONS = dict(BE='BE_Net_load', BG='BG_Net_load', IT='IT_Net_load', BADEN='BADEN')
HORIZONS = (96, 192, 336, 720)
SEEDS = (2026, 2027, 2028)


def paper_args(region, horizon, seed, device):
    settings = json.loads((ROOT / 'configs/paper.json').read_text(encoding='utf-8'))
    dataset = REGIONS[region]
    case = f'FourierDB_{region}_S336_H{horizon}_s{seed}'
    gpu = device == 'cuda' or (device == 'auto' and torch.cuda.is_available())
    if gpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the installed PyTorch environment.')
    return argparse.Namespace(**settings['shared'], **settings['regions'][region],
                              model_id=case, run_name=case, des=case, data=dataset,
                              data_path=f'{dataset}.csv', root_path=str(ROOT / 'data/dataset'),
                              checkpoints=str(ROOT / 'checkpoints'), pred_len=horizon, seed=seed,
                              use_gpu=gpu, gpu=0)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate FourierDB on regional hourly net load.')
    parser.add_argument('--dataset', choices=REGIONS, required=True)
    parser.add_argument('--horizon', type=int, choices=HORIZONS, default=96)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=2027)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    options = parser.parse_args()
    args = paper_args(options.dataset, options.horizon, options.seed, options.device)
    data = Path(args.root_path) / args.data_path
    if not data.is_file():
        parser.error(f'Dataset {data.name} is missing. See data/README.md.')
    os.chdir(ROOT)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    experiment = exp_MTS_forecasting(args)
    experiment.train(args.run_name)
    experiment.test(args.run_name)


if __name__ == '__main__':
    main()
