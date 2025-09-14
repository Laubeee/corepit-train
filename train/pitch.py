import time
import warnings
import numpy as np

import torch
from torch.utils.data import DataLoader
import torch.nn.utils.prune as prune
from torch.optim.lr_scheduler import _LRScheduler

from train.pitch_models import PitchModel, ModelTrainer
from train.datasets import collate


def get_target_from_label(lbl: float, y_templates: list[np.ndarray], label_range: tuple[int], output_dim: int, smoothing: int) -> np.ndarray:
    if lbl == int(lbl) and label_range[0] <= lbl <= label_range[1]:
        return y_templates[int(lbl) - label_range[0]]  # has template
    return get_smoothed_output_array(lbl, label_range, output_dim, smoothing)


def get_smoothed_target_templates(model: PitchModel, smoothing: int=5) -> list[np.ndarray]:
    templates = []
    for label in range(model.label_range[0], model.label_range[1] + 1):
        templates.append(get_smoothed_output_array(label, model.label_range, model.output_dim, smoothing))
    return templates


def get_smoothed_output_array(label: float, label_range: tuple[int], output_dim: int, smoothing: int) -> np.ndarray:
    y = np.zeros(output_dim)
    n_outputs_per_semitone = output_dim // (label_range[1] - label_range[0] + 1)
    if label > 0:
        output_class = (label - label_range[0]) * n_outputs_per_semitone + n_outputs_per_semitone // 2
        cents_per_output = 100 / n_outputs_per_semitone
        for i in np.arange(max(0, int(np.floor(output_class)) - smoothing), 
                        min(output_dim, int(np.ceil(output_class)) + smoothing + 1)):
            y[i] = label_cent_smoothing(i*cents_per_output, output_class*cents_per_output)
    return y


def label_cent_smoothing(cents, cents_true, variance=25):
    return np.exp(-(cents - cents_true)**2 / (2*variance**2))


def train_epoch(model: PitchModel, optimizer, loss_fn, train_loader, gpu_batch, batch_size=64, train_ll=(0.0, 0.0, 0.0), teacher=None):
    epoch_loss = 0.
    n_files = len(train_loader)
    n_batches = np.ceil(n_files / batch_size)
    fidx = 0
    outer_batches = 0
    batch_idx = 1
    train_iter = iter(train_loader)  # start preloading
    model.train()   # enable dropout, calculation of batch norm params etc.
    while fidx < n_files:  # for batch_idx in range(1, n_batches+1):
        optimizer.zero_grad()
        loss = 0.

        f_end = min(n_files, int(np.ceil(batch_idx * n_files / n_batches) + 1))
        inner_batches = 0
        for data_idx in range(fidx, f_end, gpu_batch):
            audios, targets = collate([next(train_iter) for _ in range(min(gpu_batch, f_end - data_idx))])
            
            if np.random.rand() < train_ll[2]:  # ll training train_ll = (min_s, max_s, probability):
                max_n = int(round(train_ll[1] * model.sampling_rate / model.hop_size))
                n = np.random.randint(0, max_n) + 1  # number of hops per batch-slice

                audio_chunks, target_chunks = [], []
                for audio, target in zip(audios, targets):
                    n_hops = int(np.floor((len(audio) - model.input_size) / model.hop_size)) + 1
                    n_slices = int(np.ceil(n_hops / n))  # number of chunked portions

                    audio[(n_hops - 1) * model.hop_size + model.input_size:] = 0  # set everything past the last label to 0
                    zero_padding = (n_slices * n - 1)*model.hop_size + model.input_size - len(audio)
                    if zero_padding > 0:
                        audio = np.pad(audio, (0, zero_padding))  # pad samples (end)
                        target = np.pad(target, ((0, n_slices * n - target.shape[0]), (0, 0)))  # pad targets (bottom)

                    for i in range(n_slices):  # slice
                        slc = slice(i*n*model.hop_size, ((i+1)*n - 1)*model.hop_size + model.input_size)  # slice of samples   ==  (i*n*hop_size, (i+1)*n*hop_size + (input_size - hop_size))  # slice of samples
                        audio_chunks.append(audio[slc])
                        target_chunks.append(target[i*n:(i+1)*n])
                audios, targets = audio_chunks, target_chunks
            
            input_audio = np.stack(audios)

            outputs = model(input_audio, model.sampling_rate)  # [batch, time, output]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                y = torch.stack([torch.from_numpy(t).to(model.device) for t in targets])
            cur_loss = loss_fn(outputs, y)

            if teacher:
                with torch.no_grad():
                    teacher_model, T = teacher  # higher temperature = more smoothing
                    teacher_outputs = teacher[0](input_audio, model.sampling_rate)

                    teacher_softmax = torch.softmax(teacher_outputs / T, dim=-1)
                    student_log_softmax = torch.log_softmax(outputs / T, dim=-1)
                    distillation_loss = torch.sum(teacher_softmax * (teacher_softmax.log() - student_log_softmax)) * (T**2)

                    cur_loss += distillation_loss  # = w_dl * distillation_loss + w_ll * cur_loss   w_dl, w_ll could be (1.0, 0.5) or (0.25, 0.75)  [first is indicated by hinton paper, second by pytorch tutorial]
            
            loss += cur_loss / torch.prod(torch.tensor(outputs.shape[:-1]))  # divide by batch and time steps (or all dimensions except output dimension)
            inner_batches += 1
        
        loss /= inner_batches
        fidx = f_end
        batch_idx += 1
        loss.backward()  # backprop
        optimizer.step()  # update weights
        epoch_loss += loss.item()
        outer_batches += 1
    
    model.eval()  # disable dropout, calculation of batch norm params, etc.
    
    # incremente epoch counter for datasets
    for ds in train_loader.dataset.datasets:
        if hasattr(ds, 'epoch'):
            with ds.epoch.get_lock():
                ds.epoch.value += 1
    return epoch_loss / outer_batches  #, tp_max / total_estimations, tp_lavg / total_estimations


def validate(model: PitchModel, loss_fn, valid_loader):
    tp_max, tp_lavg = 0, 0
    loss = 0.
    n_files = 0
    with torch.no_grad():
        for audios, targets, *args in valid_loader:
            outputs = model(np.stack(audios), model.sampling_rate)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                target = torch.stack([torch.from_numpy(t).to(model.device) for t in targets])  # currently only works for int pitches
            loss += (loss_fn(outputs, target) / torch.prod(torch.tensor(outputs.shape[:-1]))).item()
            
            labels = model.output_to_midi(target.mean(axis=-2).argmax(axis=-1)).round()  # infer original labels from targets
            predictions = model.output_to_midi(outputs.mean(axis=-2).argmax(axis=-1)).round()  # only works for int pitches
            tp_max += (labels == predictions).sum().numpy(force=True)
            activations = torch.sigmoid(outputs).mean(axis=-2).numpy(force=True)
            tp_lavg += (labels.numpy(force=True) == model.to_local_average_midi(activations).round()).sum()
            n_files += len(audios)
    return loss / len(valid_loader), tp_max / n_files, tp_lavg / n_files


def train_epochs(trainer: ModelTrainer, epochs: int, batch_size: int, loss_fn: callable, train_loader: DataLoader, 
                 scheduler: _LRScheduler, gpu_batch: int, valid_loader: DataLoader, train_ll: tuple, 
                 pruning: list[tuple[int, str, float]], teacher=None, model_save_path="model_#EPOCH#e_#RNG#.pt"):
    t0 = time.time()
    E0 = len(trainer.logs['train_loss']) if 'train_loss' in trainer.logs else 0
    print(f"training epochs {E0+1} - {E0+epochs}")

    print(f"Ep time      elapsed    loss val_loss val_acc_max val_acc_lavg    LRs", flush=True)  #  acc_max acc_lavg
    metrics = ["train_loss", "valid_loss", "valid_acc_max", "valid_acc_lavg", "time", "elapsed"]  # "train_acc_max", "train_acc_lavg", 
    for E in range(E0, E0+epochs):
        if pruning and pruning[0][0] == E - E0:
            t1 = time.time()
            p_epoch, p_method, p_amount = pruning.pop(0)

            layers_to_prune = [cl.conv for cl in trainer.model.model.feature_extractor.conv_layers] + \
                [trainer.model.model.feature_projection.projection] + \
                [l.conv for l in trainer.model.model.encoder.pos_conv_embed.layers] + \
                [trainer.model.downstream.linear_1, trainer.model.downstream.linear_2, trainer.model.downstream.linear_3]

            if p_method == "global":
                parameters_to_prune = [(l, 'weight') for l in layers_to_prune]
                prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=p_amount)
                # for layer in layers_to_prune:
                #     prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization)
            elif p_method == "l2_structured":
                for layer in layers_to_prune:
                    prune.ln_structured(layer, name="weight", amount=p_amount, n=2, dim=0)
                    # prune.remove(layer, 'weight')  # finalize / consolidate pruning (remove re-parameterization)
            else:
                raise NotImplementedError(f"pruning method {p_method} is not implemented")
            print(f"pruning {p_method} by {p_amount} before epoch {p_epoch} took {time.time() - t1:.3}s")
        t1 = time.time()
        loss = train_epoch(trainer.model, trainer.optimizer, loss_fn, train_loader, gpu_batch, batch_size, train_ll, teacher)  # , acc_max, acc_lavg
        if scheduler is not None:
            scheduler.step()
        vloss, vacc_max, vacc_lavg = validate(trainer.model, loss_fn, valid_loader)
        curtime = time.strftime('%H:%M:%S')
        elapsed = (time.time() - t1)/60
        for metric, value in zip(metrics, (loss, vloss, vacc_max, vacc_lavg, curtime, elapsed)):  # , acc_max, acc_lavg
            trainer.log(metric, E, value)
        lrs = "" if scheduler is None else {round(lr, 8) for lr in scheduler.get_last_lr()}
        print(f"{E+1:<2} {curtime} {elapsed:>7.2f}m {loss:>7.4f} {vloss:>8.4f} {vacc_max*100:>11.2f} {vacc_lavg*100:>12.2f}    {lrs}", flush=True)  #  {acc_max*100:>7.2f} {acc_lavg*100:>8.2f}
        if "v1." in model_save_path:
            v = "v1.5" if train_loader.dataset.wfunc else ("v1.4" if train_loader.dataset.augmentations else "v1.3")
            model_save_path = model_save_path.replace("v1.4", v)
        trainer.save_state(model_save_path
                     .replace("#EPOCH#", str(E+1))
                     .replace("#RNG#", "-".join([str(e) for e in trainer.model.label_range])))
    t = time.time() - t0
    print(f"total: {t:.0f}s = {t/60:.1f}min = {t/3600:.1f}h")

