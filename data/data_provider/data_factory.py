from torch.utils.data import DataLoader

from data.data_provider.netload_loader import Dataset_NetLoad


def _dataset(args, split):
    return Dataset_NetLoad(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=split,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=int(args.embed == 'timeF'),
        freq=args.freq,
        cycle=args.cycle,
        data_preprocess_mode=args.data_preprocess_mode,
    )


def infer_feature_dim(args):
    dataset = _dataset(args, 'train')
    args.enc_in = args.dec_in = args.c_out = dataset.feature_dim
    args.num_entities = dataset.num_entities
    return dataset.feature_dim


def data_provider(args, flag):
    dataset = _dataset(args, flag)
    training = flag == 'train'
    loader = DataLoader(
        dataset,
        batch_size=args.eval_batch_size if flag == 'test' else args.batch_size,
        shuffle=training,
        drop_last=training,
        num_workers=args.num_workers,
    )
    return dataset, loader
