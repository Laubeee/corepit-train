import time
import numpy as np

import torch
from torch.utils.data import DataLoader
from scipy.io import wavfile

from train.instrument_models import InstrumentModel, ModelTrainerI
from train.datasets import collate_i


def train_epoch(model: InstrumentModel, optimizer, loss_fn, train_loader, gpu_batch, output_smoothing, y_templates, batch_size=64, train_ll=(0.0, 0.0, 0.0)):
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
            audios, labels_p, weights, labels_i = collate_i([next(train_iter) for _ in range(min(gpu_batch, f_end - data_idx))])

            for i in range(len(weights)):  # convert multi-pitch weights to "instrument weight" (max pitch weight)
                if isinstance(labels_p[i], list):  # multipitch. Note that we test pitch labels as weights are always lists
                    if len(weights[i]) > 0:
                        weights[i] = np.array([w.max() if len(w) > 0 else 1.0 for w in weights[i]]).reshape((-1, 1))  # take max weight or 0 if no pitch is available

            if np.random.rand() < train_ll[2]:  # ll training train_ll = (min_s, max_s, probability):
                max_n = int(round(train_ll[1] * model.sampling_rate / model.hop_size))
                n = np.random.randint(0, max_n) + 1  # number of hops per batch-slice

                audio_chunks, label_chunks, weight_chunks = [], [], []
                for audio, label_i, weight in zip(audios, labels_i, weights):
                    n_hops = int(np.floor((len(audio) - model.input_size) / model.hop_size)) + 1
                    n_slices = int(np.ceil(n_hops / n))  # number of chunked portions

                    audio[(n_hops - 1) * model.hop_size + model.input_size:] = 0  # set everything past the last label to 0
                    zero_padding = (n_slices * n - 1)*model.hop_size + model.input_size - len(audio)
                    if zero_padding > 0:
                        audio = np.pad(audio, (0, zero_padding))  # pad samples

                    if len(weight) > 0:
                        p = n_slices * n - len(weight)
                        weight = np.pad(weight, (0, p) if weight.ndim == 1 else ((0, p), (0, 0)))  # pad weights
                    
                    if isinstance(label_i, (float, int, np.number)):  # single pitch -> calculate once and repeat for every time step
                        label_i = np.hstack((np.repeat(np.uint8(label_i), n_hops), np.repeat(0, n_slices * n - n_hops)))
                    else:
                        raise ValueError(f"invalid label type: {type(label_i)}")

                    for i in range(n_slices):  # slice
                        slc = slice(i*n*model.hop_size, ((i+1)*n - 1)*model.hop_size + model.input_size)  # slice of samples   ==  (i*n*hop_size, (i+1)*n*hop_size + (input_size - hop_size))  # slice of samples
                        audio_chunks.append(audio[slc])
                        label_chunks.append(label_i[i*n:(i+1)*n])  # TODO: add conditionally, if we have weights that we can set to 0
                        weight_chunks.append(weight[i*n:(i+1)*n] if len(weight) > 0 else [])
                audios, labels_i, weights = audio_chunks, label_chunks, weight_chunks

            outputs = model(np.stack(audios), model.sampling_rate)  # [batch, time, output]

            target_outputs = []
            for chunk_labels, chunk_weights in zip(labels_i, weights):
                ws = torch.from_numpy(np.stack(chunk_weights) if len(chunk_weights) > 0 else np.array(1.0)).to(model.device)
                if isinstance(chunk_labels, np.ndarray): # label for every time step -> calculate outputs for each time step
                    target_outputs.append(torch.stack([y_templates[lbl] for lbl in chunk_labels])*ws)
                elif isinstance(chunk_labels, (float, int, np.number)):  # single pitch -> calculate once and repeat for every time step
                    target_outputs.append(y_templates[chunk_labels].expand(outputs.shape[1], -1)*ws)  # expand = broadcast_to
                else:
                    raise ValueError(f"invalid label type: {type(chunk_labels)}")

            y = torch.stack(target_outputs)
            loss += loss_fn(outputs, y) / torch.prod(torch.tensor(outputs.shape[:-1]))  # divide by batch and time steps (or all dimensions except output dimension)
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
    return epoch_loss / outer_batches


def validate(model: InstrumentModel, loss_fn, valid_loader, y_templates):
    tp_max = 0
    loss = 0.
    n_files = 0
    with torch.no_grad():
        for audios, labels_p, weights, labels_i in valid_loader:
            outputs = model(np.stack(audios), model.sampling_rate)
            target = torch.stack([y_templates[lbl] for lbl in labels_i])
            y = target.unsqueeze(1).broadcast_to(outputs.shape)
            loss += (loss_fn(outputs, y) / torch.prod(torch.tensor(outputs.shape[:-1]))).item()
            
            labels = np.stack(labels_i)
            predictions = outputs.mean(axis=-2).argmax(axis=-1).numpy(force=True)
            tp_max += (labels == predictions).sum()
            n_files += len(audios)
    return loss / len(valid_loader), tp_max / n_files


def train_epochs(trainer: ModelTrainerI, epochs: int, batch_size: int, loss_fn: callable, output_smoothing: int, 
                 train_loader: DataLoader, gpu_batch: int, valid_loader: DataLoader, train_ll: tuple, 
                 model_save_path="model_#EPOCH#e.pt"):
    t0 = time.time()
    y_templates = torch.eye(12, dtype=torch.float32, device=trainer.model.device)  # TODO: take number of classes from model params

    E0 = len(trainer.logs['train_loss']) if 'train_loss' in trainer.logs else 0
    print(f"training epochs {E0+1} - {E0+epochs}")

    print(f"Ep time      elapsed    loss val_loss val_acc", flush=True)
    metrics = ["train_loss", "valid_loss", "valid_acc", "time", "elapsed"]
    for E in range(E0, E0+epochs):
        t1 = time.time()
        loss = train_epoch(trainer.model, trainer.optimizer, loss_fn, train_loader, gpu_batch, output_smoothing, y_templates, batch_size, train_ll)  # , acc_max, acc_lavg
        vloss, vacc = validate(trainer.model, loss_fn, valid_loader, y_templates)
        curtime = time.strftime('%H:%M:%S')
        elapsed = time.time() - t1
        for metric, value in zip(metrics, (loss, vloss, vacc, curtime, elapsed)):  # , acc_max, acc_lavg
            trainer.log(metric, E, value)
        print(f"{E+1:<2} {curtime} {elapsed:>7.1f}s {loss:>7.4f} {vloss:>8.4f} {vacc*100:>11.2f}", flush=True)  #  {acc_max*100:>7.2f} {acc_lavg*100:>8.2f}
        if "v1." in model_save_path:
            v = "v1.5" if train_loader.dataset.wfunc else ("v1.4" if train_loader.dataset.augmentations else "v1.3")
            model_save_path = model_save_path.replace("v1.4", v)
        trainer.save_state(model_save_path.replace("#EPOCH#", str(E+1)))
    t = time.time() - t0
    print(f"total: {t:.0f}s = {t/60:.1f}min = {t/3600:.1f}h")
