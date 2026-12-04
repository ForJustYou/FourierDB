import torch

from src.models import CombinedFreqNet


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.model_dict = {'CombinedFreqNet': CombinedFreqNet}
        self.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
