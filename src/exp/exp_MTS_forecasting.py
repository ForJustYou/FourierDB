from data.data_provider.data_factory import data_provider, infer_feature_dim
from src.exp.exp_basic import Exp_Basic
from src.utils.tools import EarlyStopping, adjust_learning_rate
from src.utils.metrics import MAE, MSE, RMSE, MAPE, MSPE, SMAPE, R2
from pathlib import Path
try:
    from src.utils.genCompareImg import generate_test_range_plots
except Exception:
    generate_test_range_plots = None
import torch
import torch.nn as nn
from torch import optim
import os
import time
import json
from src.utils.performance import model_statistics, profile_inference, synchronize
import warnings
import numpy as np
from datetime import datetime, timezone
import src.utils.log as log


warnings.filterwarnings('ignore')

class exp_MTS_forecasting(Exp_Basic):
    def __init__(self, args):
        infer_feature_dim(args)
        super(exp_MTS_forecasting, self).__init__(args)
        data_name = getattr(self.args, "data_path", None)
        if not data_name:
            data_path = getattr(self.args, "data_path", "")
            data_name = os.path.splitext(os.path.basename(str(data_path)))[0] or "data"
        log.init_csv_logger(
            self.args.model,
            data_name,
            params=vars(self.args),
            data_subdir=data_name,
        )
        self.logger = log.Logger
        self.performance = model_statistics(self.model, self.device, self.args.use_amp)
        print('[performance] ' + json.dumps(self.performance, ensure_ascii=False))

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self, loss_type):
        if loss_type.upper() == 'HUBER':
            criterion = nn.SmoothL1Loss(beta=float(getattr(self.args,'huber_beta',0.5)))
        elif loss_type == 'MAE':
            criterion = nn.L1Loss()
        else:
            criterion = nn.MSELoss()
        return criterion

    @staticmethod
    def _unpack_batch(batch):
        if len(batch) == 6:
            batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index, entity_id = batch
        else:
            batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index = batch
            entity_id = None
        return batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index, entity_id

    def _model_forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id):
        if self.args.model == "DeformPQ":
            return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id)
        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index)

    def _forecast_with_aux(self,batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id):
        core=self.model.module if isinstance(self.model,nn.DataParallel) else self.model
        if getattr(core,'supports_auxiliary_forecast',False):
            return self.model(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id,return_auxiliary=True)
        output=self._model_forward(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id)
        return (output[0] if self.args.output_attention else output),None

    def _training_objective(self,output,auxiliary,truth,criterion):
        f_dim=-1 if self.args.features=='MS' else 0
        main=criterion(output[:,-self.args.pred_len:,f_dim:],truth[:,-self.args.pred_len:,f_dim:])
        if auxiliary is None:return main,{}
        core=self.model.module if isinstance(self.model,nn.DataParallel) else self.model
        weather=core.auxiliary_loss(auxiliary,truth)
        return main+core.auxiliary_weight*weather,{'main_loss':float(main.detach()),getattr(core,'auxiliary_loss_name','weather_mse'):float(weather.detach())}

    @staticmethod
    def _calc_metrics(pred, true):
        if pred.shape != true.shape:
            raise ValueError(f'Prediction/target shapes must match: {pred.shape} vs {true.shape}')
        return {
            "mae": MAE(pred, true),
            "mse": MSE(pred, true),
            "rmse": RMSE(pred, true),
            "r2": R2(pred, true),
            "mape": MAPE(pred, true),
            "mspe": MSPE(pred, true),
            "smape": SMAPE(pred, true),
        }


    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        loss_weights = []
        preds = []
        trues = []
        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(vali_loader):
                batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index, entity_id = self._unpack_batch(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                cycle_index = cycle_index.float().to(self.device)
                if entity_id is not None:
                    entity_id = entity_id.long().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self._model_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id)[0]
                        else:
                            outputs = self._model_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id)
                else:
                    if self.args.output_attention:
                        outputs = self._model_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id)[0]
                    else:
                        outputs = self._model_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss = criterion(outputs, batch_y)
                total_loss.append(loss.item())
                loss_weights.append(batch_x.shape[0])
                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())
        total_loss = np.average(total_loss, weights=loss_weights)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        # S/MS have one selected target channel; M retains every output channel.
        metrics = self._calc_metrics(preds, trues)
        self.model.train()
        return total_loss, metrics


    def train(self, setting):

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        if train_steps == 0 or self.args.train_epochs <= 0:
            raise ValueError('Require positive train_epochs and at least one training batch')
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, delta=1e-16)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion(self.args.loss)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        synchronize(self.device)
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        training_start = time.perf_counter()
        epoch_seconds, trained_samples = [], 0
        auxiliary_history=[]
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            component_sums={};component_count=0

            self.model.train()
            synchronize(self.device)
            epoch_time = time.perf_counter()
            for i, batch in enumerate(train_loader):
                deadline = getattr(self.args, 'experiment_deadline_utc', '')
                if deadline and datetime.now(timezone.utc) >= datetime.fromisoformat(deadline):
                    print('[deadline reached] stop training; case is incomplete', flush=True)
                    raise SystemExit(75)
                batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index, entity_id = self._unpack_batch(batch)
                iter_count += 1
                trained_samples += batch_x.shape[0]
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                cycle_index = cycle_index.float().to(self.device)
                if entity_id is not None:
                    entity_id = entity_id.long().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs,auxiliary=self._forecast_with_aux(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id)
                        loss,parts=self._training_objective(outputs,auxiliary,batch_y,criterion)
                else:
                    outputs,auxiliary=self._forecast_with_aux(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id)
                    loss,parts=self._training_objective(outputs,auxiliary,batch_y,criterion)
                train_loss.append(loss.item())
                if auxiliary is not None:
                    for key,value in parts.items():component_sums[key]=component_sums.get(key,0.)+value*batch_x.shape[0]
                    component_count+=batch_x.shape[0]

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            synchronize(self.device)
            epoch_seconds.append(time.perf_counter() - epoch_time)
            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_seconds[-1]))
            train_loss = np.average(train_loss)
            validation_criterion = nn.MSELoss() if getattr(self.args, 'validation_loss', 'same') == 'MSE' else criterion
            vali_loss, vali_metrics = self.vali(vali_data, vali_loader, validation_criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss))
            print("Vali: MAE {0:.7f} MSE {1:.7f} RMSE {2:.7f} MAPE {3:.7f} MSPE {4:.7f} SMAPE {5:.7f}".format(
                vali_metrics['mae'], vali_metrics['mse'], vali_metrics['rmse'],
                vali_metrics['mape'], vali_metrics['mspe'], vali_metrics['smape']))
            print('Vali: R2 {}'.format(vali_metrics['r2']))
            if component_count:
                row={'epoch':epoch+1,**{k:v/component_count for k,v in component_sums.items()},'validation_primary_loss':float(vali_loss)}
                auxiliary_history.append(row)
                print('['+getattr(self.model.module if isinstance(self.model,nn.DataParallel) else self.model,'auxiliary_task_name','weather')+' training] '+json.dumps(row))
                with open(os.path.join(path,'auxiliary_history.json'),'w',encoding='utf-8') as handle:json.dump(auxiliary_history,handle,indent=2)
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print(f"Early stopping on validation score {early_stopping.best_score}")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        synchronize(self.device)
        self.performance.update(
            training_wall_seconds=time.perf_counter() - training_start,
            training_epoch_mean_seconds=float(np.mean(epoch_seconds)),
            training_samples_per_second=trained_samples / sum(epoch_seconds),
            epochs_completed=len(epoch_seconds),
            training_peak_gpu_mb=(torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == 'cuda' else None))
        with open(os.path.join(path, 'performance.json'), 'w', encoding='utf-8') as f:
            json.dump(self.performance, f, indent=2, ensure_ascii=False)
        print('[training performance] ' + json.dumps(self.performance, ensure_ascii=False))
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            checkpoint_dir = os.path.join(self.args.checkpoints, setting)
            self.model.load_state_dict(torch.load(os.path.join(checkpoint_dir, 'checkpoint.pth'), map_location=self.device))
            performance_path = os.path.join(checkpoint_dir, 'performance.json')
            if os.path.exists(performance_path):
                with open(performance_path, encoding='utf-8') as f:
                    saved = json.load(f)
                self.performance.update({k: v for k, v in saved.items() if k.startswith('training_') or k == 'epochs_completed'})

        if len(test_loader) == 0:
            raise ValueError('No test windows for the requested prediction length')
        preds = []
        trues = []
        weather_predictions=[];weather_daily=[];weather_truth=[]
        calendar_gate = getattr(getattr(self.model, 'calendar_head', None), 'residual_gate', None)
        gate_values = []
        def collect_gate(module, inputs, output):
            gate_values.append(output[..., -1].detach().cpu().numpy())
        gate_hook = calendar_gate.register_forward_hook(collect_gate) if calendar_gate is not None else None

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                batch_x, batch_y, batch_x_mark, batch_y_mark, cycle_index, entity_id = self._unpack_batch(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                cycle_index = cycle_index.float().to(self.device)
                if entity_id is not None:
                    entity_id = entity_id.long().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():outputs,auxiliary=self._forecast_with_aux(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id)
                else:outputs,auxiliary=self._forecast_with_aux(batch_x,batch_x_mark,dec_inp,batch_y_mark,cycle_index,entity_id)
                if auxiliary is not None and 'weather_prediction' in auxiliary:
                    core=self.model.module if isinstance(self.model,nn.DataParallel) else self.model
                    weather_predictions.append(auxiliary['weather_prediction'].detach().cpu().numpy())
                    weather_daily.append(auxiliary['weather_daily'].detach().cpu().numpy())
                    weather_truth.append(batch_y[:,-self.args.pred_len:,:].index_select(-1,core.weather_indices).detach().cpu().numpy())

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.reshape(-1, shape[-1])).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(-1, shape[-1])).reshape(shape)
        
                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

        if gate_hook is not None:
            gate_hook.remove()
        self.performance.update(profile_inference(
            lambda: self._model_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, cycle_index, entity_id),
            batch_x.shape[0], self.device, self.args.use_amp,
            getattr(self.args, 'profile_warmup', 10), getattr(self.args, 'profile_repeats', 50)))
        print('[inference performance] ' + json.dumps(self.performance, ensure_ascii=False))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if gate_values:
            np.save(os.path.join(folder_path, 'calendar_alpha.npy'), np.concatenate(gate_values))
        # S/MS have one selected target channel; M retains every output channel.
        metrics = self._calc_metrics(preds, trues)
        metric_scope = ('all_horizons_all_channels' if self.args.features == 'M'
                        else 'all_horizons_target_only')
        print(f'Accuracy scope: {metric_scope}, {preds.shape[1]} prediction steps, '
              f'{preds.shape[2]} channels, {preds.shape[0]} windows')
        print("mae:{}".format(metrics['mae']))
        print("mse:{}".format(metrics['mse']))
        print("rmse:{}".format(metrics['rmse']))
        print("r2:{}".format(metrics['r2']))
        print("mape:{}".format(metrics['mape']))
        print("mspe:{}".format(metrics['mspe']))
        print("smape:{}".format(metrics['smape']))

        self.logger.log({
            'time': datetime.now().isoformat(timespec="seconds"),
            'setting': setting,
            **self.performance,
            'metric_scope': metric_scope,
            'metric_scale': 'original' if self.args.inverse else 'standardized',
            'test_mae': '{:.4f}'.format(metrics['mae']),
            'test_mse': '{:.4f}'.format(metrics['mse']),
            'test_rmse': '{:.4f}'.format(metrics['rmse']),
            'test_r2': '{:.6f}'.format(metrics['r2']),
            'test_mape': '{:.4f}'.format(metrics['mape']),
            'test_mspe': '{:.4f}'.format(metrics['mspe']),
            'test_smape': '{:.4f}'.format(metrics['smape']),
        })

        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mae:{}, mse:{}, rmse:{}, mape:{}, mspe:{}, smape:{}'.format(
            metrics['mae'], metrics['mse'], metrics['rmse'],
            metrics['mape'], metrics['mspe'], metrics['smape']))
        f.write('\nr2:{}'.format(metrics['r2']))
        f.write('\nperformance: ' + json.dumps(self.performance, ensure_ascii=False))
        f.write('\nmetric_scope: ' + metric_scope + '; metric_scale: ' + ('original' if self.args.inverse else 'standardized'))
        f.write('\n')
        f.write('\n')
        f.close()

        with open(folder_path + 'metrics.json', 'w', encoding='utf-8') as f:
            json.dump({'accuracy': {k: float(v) if np.isfinite(v) else None for k, v in metrics.items()},
                       'evaluation_windows': int(preds.shape[0]),
                       'prediction_steps': int(preds.shape[1]),
                       'prediction_channels': int(preds.shape[2]),
                       'r2_aggregation': 'uniform_average_over_channels',
                       'performance': self.performance,
                       'metric_scope': metric_scope,
                       'metric_scale': 'original' if self.args.inverse else 'standardized',
                       'performance_scope': 'inference forward only; excludes IO and device transfers; training wall includes validation/checkpointing; epoch excludes validation',
                       'args': vars(self.args)}, f, indent=2, ensure_ascii=False, allow_nan=False)
        if weather_predictions:
            core=self.model.module if isinstance(self.model,nn.DataParallel) else self.model
            wp=np.concatenate(weather_predictions);wt=np.concatenate(weather_truth);daily=np.concatenate(weather_daily)
            normalized_mse=float(np.mean((wp-wt)**2));mean=core.weather_mean.detach().cpu().numpy();scale=core.weather_scale.detach().cpu().numpy()
            wp=wp*scale+mean;wt=wt*scale+mean;daily=daily*scale+mean
            weather_report={'scope':'all_horizons_per_weather_column_original_units','normalized_mse':normalized_mse,'columns':{}}
            for index,name in enumerate(core.weather_columns):
                weather_report['columns'][name]={method:{'mae':float(MAE(values[:,:,index:index+1],wt[:,:,index:index+1])),'mse':float(MSE(values[:,:,index:index+1],wt[:,:,index:index+1])),'rmse':float(RMSE(values[:,:,index:index+1],wt[:,:,index:index+1])),'r2':float(R2(values[:,:,index:index+1],wt[:,:,index:index+1]))} for method,values in [('forecast',wp),('daily_naive',daily)]}
            with open(folder_path+'weather_metrics.json','w',encoding='utf-8') as handle:json.dump(weather_report,handle,indent=2)
            print('[weather test] '+json.dumps(weather_report))
            np.save(folder_path+'weather_pred.npy',wp);np.save(folder_path+'weather_true.npy',wt)
            with open(folder_path+'metrics.json',encoding='utf-8') as handle:combined=json.load(handle)
            combined['weather']=weather_report
            with open(folder_path+'metrics.json','w',encoding='utf-8') as handle:json.dump(combined,handle,indent=2,allow_nan=False)
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        if generate_test_range_plots is not None:
            try:
                generate_test_range_plots(
                    folder=Path(folder_path),
                    pred=preds,
                    true=trues,
                    range_start=getattr(self.args, "plot_range_start", -1),
                    range_end=getattr(self.args, "plot_range_end", -1),
                    best_window=getattr(self.args, "plot_best_window", 336),
                    feature_index=-1,
                    horizon_index=-1,
                    max_points=2000,
                )
            except Exception as exc:
                print(f"[warn] range image generation failed: {exc}")

        return
