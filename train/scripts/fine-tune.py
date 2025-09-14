"""
Train a model from scratch or continue training a provided model.
Use with python -m train.scripts.train_d2v_v2 [args]
"""

import os
import shutil
import argparse
import time
from functools import partial as partialfunc

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LinearLR

from train.datasets import NumpyDataset, collate, collate_i, INSTRUMENT_FAM_STR2ID
from train.pitch_models import Data2VecFineTuning, MERTv0pFineTuning, ModelTrainer
from train.instrument_models import Data2VecFineTuningI, MERTv0pFineTuningI, ModelTrainerI
from train.model_utils import get_target_times
from train.pitch import train_epochs, get_target_from_label, get_smoothed_target_templates
from train.instrument import train_epochs as train_epochs_i
from train.utils import loudness_based_weighting, uniform_weighting, get_augmentations, get_parameterized_augmentations, file_copy_no_overwrite

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("epochs", type=int, help="number of epochs to train")
    p.add_argument("base_dir", type=str, help="base directory")
    p.add_argument("--cache_dir", type=str, help="cache directory (local disk/ssd for faster access to data)")
    p.add_argument("--copy_all", action="store_true", help="copy not just aduiomentations data, but also the larger datasets (local disk/ssd for faster access to data)")
    p.add_argument("--model", type=str, help="continue training the provided model")
    p.add_argument("--chunk_seconds", type=float, default=4.0, help="size of data chunks")  # 4.005
    p.add_argument("--nsynth_n_repetitions", type=int, default=1, help="artificially repeat NSynth dataset n times per epoch")
    p.add_argument("--vocalset_n_repetitions", type=int, default=1, help="artificially repeat VocalSet dataset n times per epoch")
    p.add_argument("--mir1k_n_repetitions", type=int, default=1, help="artificially repeat MIR-1K dataset n times per epoch")
    p.add_argument("--maestro_n_repetitions", type=int, default=1, help="artificially repeat MAESTRO dataset n times per epoch")
    p.add_argument("--augmentations", action="store_true", help="use data augmentation (all)")
    p.add_argument("--augment_nsynth", action="store_true", help="use data augmentation for NSynth")
    p.add_argument("--augment_vocals", action="store_true", help="use data augmentation for VocalSet and MIR-1K")
    p.add_argument("--augment_maestro", action="store_true", help="use data augmentation for MAESTRO")
    p.add_argument("--augmentations_rampup_epochs", type=int, default=0, help="number of epochs where augmentations are partially ignored (with decreasing likelihood)")
    p.add_argument("--augmentation_strengths", type=float, nargs=14, default=[0.0]*14, help="which data augmentations to apply at which strength: pitch-shift [midi, p], white noise [dB, p], colored noise [dB, p], bgnoise [dB, p], reverb [p], clipping [percentile, p], EQ [p], pass-filters [p], tanh [p]")
    p.add_argument("--use_sox", action="store_true", help="enable pitch shifting with SoX / pysox")
    p.add_argument("--weighting", action="store_true", help="enable target weighting to mitigate silence and noise")
    p.add_argument("--maestro_weighting", type=str, default="log", help="maestro weighting scheme. raw, log, or uniform")
    p.add_argument("--mitigate_nonpitched", action="store_true", help="additionally penalize weights of files that are likely not to contain an actual pitch")
    p.add_argument("--binarize_nsynth_weights", type=float, default=0.0, help="value to binarize NSynth weights")
    p.add_argument("--train_for_low_latency_prob", type=float, default=0.0, help="probability for randomized LL training where the samples are divided into much smaller sequences. Default: 0.0 (no LL-training)")
    p.add_argument("--train_for_low_latency_min_s", type=float, default=0.02, help="if randomized LL training is enabled, this is the min amount of seconds a chunk should have. Default: 0.02")
    p.add_argument("--train_for_low_latency_max_s", type=float, default=0.5, help="if randomized LL training is enabled, this is the max amount of seconds a chunk should have. Default: 0.5")
    p.add_argument("--lr", type=float, default=0.001, help="learning rate")
    p.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine", "cosine_wr", "linear"], help="Choose the learning rate scheduler: none, cosine, cosine_wr")
    p.add_argument("--T_max", type=int, default=10, help="Maximum number of iterations for cosine annealing")
    p.add_argument("--T_0", type=int, default=10, help="Number of iterations for the first restart in cosine_wr")
    p.add_argument("--T_mult", type=int, default=1, help="Factor by which T_i is multiplied after each restart")
    p.add_argument("--eta_min", type=float, default=1e-6, help="Minimum learning rate")
    p.add_argument("--start_factor", type=float, default=1.0, help="starting factor for linear LR scheduler")
    p.add_argument("--end_factor", type=float, default=0.1, help="ending factor for linear LR scheduler")

    p.add_argument("-B", "--batch_size", type=int, default=64, help="number of steps before updating weights")
    p.add_argument("--gpu_batch", type=int, default=16, help="number of steps submitted to GPU for calculation")
    p.add_argument("--dataloader_workers", type=int, default=2, help="num_workers passed to dataloader")
    p.add_argument("--output_smoothing", type=int, default=5, help="width of label blur (in both directions)")
    p.add_argument("--prediction_local_avg_neighborhood", type=int, default=4, help="neighboring outputs to consider for prediction (in both directions)")
    p.add_argument("--limit_files", type=int, default=0, help="limit number of training and validation files. Useful for trial runs.")
    p.add_argument("-o", "--output", type=str, default="finetune_d2v_v2_#EPOCH#e_#RNG#_trainer.pt", help="output pattern for checkpoints")

    p.add_argument("--model_architecture", type=str, default="d2v", help="model architecture")
    p.add_argument("--min_label", type=int, default=21, help="smallest midi note represented in output layer")
    p.add_argument("--max_label", type=int, default=108, help="highest midi note represented in output layer")
    p.add_argument("--n_outputs_per_semitone", type=int, default=5, help="number of outputs per semitone in output layer")
    p.add_argument("-H", "--hidden_units", type=int, nargs="+", default=[512], help="hidden units: e.g. '--hidden_units 128 512'. Default [512]")
    p.add_argument("-D", "--dropout", type=float, nargs="+", default=[0.0], help="hidden units: e.g. '--dropout 0.2 0.1'. Default [0.0]")
    # p.add_argument("-H", "--hidden_units", type=int, action="append", help="hidden units: e.g '-H 512 -H 1024'. Default: [512]")  # note: defaults are appended - verwriting default value needs manual logic
    p.add_argument("--n_pos_conv_embed_layers", type=int, default=-1, help="number of positional convolutional embedding layers to keep (0-5)")
    p.add_argument("--n_attention_layers", type=int, default=0, help="number of attention layers to keep (0-12 for base / 0-24 for big models)")
    p.add_argument("--concat_feature_extractor", action="store_true", help="concatenate last layer with outputs from feature extractor. If n_attention_layers is 0, the output is taken from the last pos_conv_embed layer")

    # fine-tuning arguments
    p.add_argument("--train_encoder_with_lr", type=float, default=0.0, help="unfreeze encoder during training (pos_conv_embed + transformer) and train with specified learning rate. 0 (default) keeps encoder frozen.")
    p.add_argument("--reset_encoder", action="store_true", help="reset / re-initialize all parameters in the encoder")
    p.add_argument("--train_FE_with_lr", type=float, default=0.0, help="unfreeze feature extractor during training (+ projection) and train with specified learning rate. 0 (default) keeps FE frozen.")
    p.add_argument("--reset_FE", action="store_true", help="reset / re-initialize all parameters in the feature extractor")

    # pruning arguments
    methods = ["global", "l2_structured"]  # l1_structured, ...
    p.add_argument("--prune_at_epochs", type=int, nargs="+", default=[], help="list of epochs, before which pruning should be applied. Epochs refers to the epochs in the current run, i.e. starts at 0 when continueing earlier training.")
    p.add_argument("--pruning_methods", choices=methods, nargs="+", default=[], help=f"list of pruning methods, corresponding to a specified epoch. Methods have to be one of: {', '.join(methods)}")
    p.add_argument("--pruning_amounts", type=float, nargs="+", default=[], help="list of pruning amounts, corresponding to a specified epoch. has to be 0.0 < a < 1.0")

    # instrument classification
    p.add_argument("--instrument_classification", action="store_true", help="enable instrument classification instead of pitch classification") 

    return(p.parse_args())


def main():
    args = cmdline_args()
    print(args, flush=True)

    # sanitize input: can't train or reset feature extractor without doing the same for the encoder
    if args.train_FE_with_lr > 0 and args.train_encoder_with_lr == 0:
        print(f"INFO: setting train_encoder_with_lr to {args.train_FE_with_lr} due to train_FE_with_lr argument", flush=True)
        args.train_encoder_with_lr = args.train_FE_with_lr
    if args.reset_FE and not args.reset_encoder:
        print("INFO: enabling reset_encoder option due to reset_FE argument", flush=True)
        args.reset_encoder = True

    hidden_units = [e for e in args.hidden_units if e > 0]  # allow [0] to pass no hidden unit (and validate faulty inputs)
    if np.sum(args.dropout) > 0.0:  # ignore dropout if all 0
        dropout = args.dropout + [0.0] * (len(hidden_units) - len(args.dropout))  # pad with zeros if needed
        hidden_units = [(e,d) for e,d in zip(hidden_units, dropout[:len(hidden_units)])]
    # hidden_units = args.hidden_units if args.hidden_units else [512]  # default value for hidden_units  (for append option)
    
    pruning = None
    pe = len(args.prune_at_epochs)
    if pe > 0:
        pm, pa = len(args.pruning_methods), len(args.pruning_amounts)
        if pm == 0 or pa != pe:
            raise ValueError(f"Invalid combination of pruning settings: {pe} prunings but {pa} amounts / {pm} methods")
        pruning_methods = args.pruning_methods[:pe] + [args.pruning_methods[-1]]*(pe-pm)  # crop list or expand (repeat last)
        pruning = [(e, m, a) for e, m, a in zip(args.prune_at_epochs, pruning_methods, args.pruning_amounts)]
        pruning.sort(key=lambda e: e[0])  # ensure sorted lists

    cs = args.chunk_seconds
    aug_rampup = args.augmentations_rampup_epochs
    nsynth_reps = args.nsynth_n_repetitions
    vs_reps = args.vocalset_n_repetitions
    mir1k_reps = args.mir1k_n_repetitions
    maestro_reps = args.maestro_n_repetitions

    base_dir = os.path.abspath(args.base_dir)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    model_save_path = os.path.join(base_dir, "models", args.model_architecture)

    model_trainer_class = ModelTrainerI if args.instrument_classification else ModelTrainer

    if args.model:
        trainer = model_trainer_class.load(os.path.join(model_save_path, args.model))
        tmm = trainer.model.model
        if args.train_encoder_with_lr:
            if not trainer.model.train_encoder:  # switch to training the encoder:
                trainer.model.train_encoder = True
                assert len(trainer.optimizer.param_groups) >= 1
                trainer.optimizer.add_param_group({'params': tmm.encoder.parameters(), 'lr': args.train_encoder_with_lr})
                for p in tmm.encoder.parameters():  # un-freeze encoder
                    p.requires_grad = True
            else:
                trainer.optimizer.param_groups[1]['lr'] = args.train_encoder_with_lr
        if args.train_FE_with_lr:
            if not trainer.model.train_FE:  # switch to training the encoder:
                trainer.model.train_FE = True
                assert len(trainer.optimizer.param_groups) == 2
                params = list(tmm.feature_extractor.parameters()) + list(tmm.feature_projection.parameters())
                trainer.optimizer.add_param_group({'params': params, 'lr': args.train_FE_with_lr})
                for p in params:  # un-freeze FE and projection
                    p.requires_grad = True
            else:
                trainer.optimizer.param_groups[2]['lr'] = args.train_FE_with_lr
        trainer.optimizer.param_groups[0]['lr'] = args.lr  # override lr with new lr  TODO: switch to "named" parameter groups (just add 'name' to dictionary) ?
    else:
        if args.instrument_classification:
            ModelClass = { "d2v": Data2VecFineTuningI, "mert_v0p": MERTv0pFineTuningI }[args.model_architecture]
            model = ModelClass(
                n_classes=12, 
                n_hidden_units=hidden_units,
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_layers=(args.n_pos_conv_embed_layers, args.n_attention_layers),
                train_encoder=args.train_encoder_with_lr > 0,
                train_FE=args.train_FE_with_lr > 0,
                concat_feature_extractor=args.concat_feature_extractor)
        else:
            ModelClass = { "d2v": Data2VecFineTuning, "mert_v0p": MERTv0pFineTuning }[args.model_architecture]
            model = ModelClass(
                label_range=(args.min_label, args.max_label), 
                n_outputs_per_semitone=args.n_outputs_per_semitone, 
                n_hidden_units=hidden_units,
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_layers=(args.n_pos_conv_embed_layers, args.n_attention_layers),
                prediction_local_avg_neighborhood=args.prediction_local_avg_neighborhood,
                train_encoder=args.train_encoder_with_lr > 0,
                train_FE=args.train_FE_with_lr > 0,
                concat_feature_extractor=args.concat_feature_extractor)
        
        optimizer = torch.optim.Adam(model.downstream.parameters(), lr=args.lr)
        if args.train_encoder_with_lr > 0:
            optimizer.add_param_group({'params': model.model.encoder.parameters(), 'lr': args.train_encoder_with_lr })
        if args.train_FE_with_lr > 0:
            p = list(model.model.feature_extractor.parameters()) + list(model.model.feature_projection.parameters())
            optimizer.add_param_group({'params': p, 'lr': args.train_FE_with_lr })
        trainer = model_trainer_class(model, optimizer)
    
    # reset params -- works only for standard modules, see https://discuss.pytorch.org/t/reset-model-weights/19180
    if args.reset_FE:
        for m in trainer.model.model.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
    elif args.reset_encoder:
        for m in trainer.model.model.encoder.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

    sr = trainer.model.sampling_rate
    chunks_folder = f"{cs:.3f}s-chunks-at-{sr}hz"
    
    nsynth_train_folder = os.path.join(base_dir, "data", "NSynth", "nsynth-train", chunks_folder)
    nsynth_valid_folder = os.path.join(base_dir, "data", "NSynth", "nsynth-valid", chunks_folder)
    vocalset_folder = os.path.join(base_dir, "data", "VocalSet", chunks_folder)
    mir1k_folder = os.path.join(base_dir, "data", "MIR-1K", chunks_folder)
    maestro_folder = os.path.join(base_dir, "data", "MAESTRO", chunks_folder + "-w400-h320", "train")  # validation
    for f in [nsynth_train_folder, nsynth_valid_folder, vocalset_folder, mir1k_folder]:
        if not os.path.isdir(f):
            raise ValueError(f"Error: no folder found for Numpy data: {f}")

    cache_id_path = None
    if args.cache_dir:
        cache_id = time.strftime(f"%Y-%m-%d_%H_%M_%S_{np.random.rand():.9f}")
        os.makedirs(os.path.join(args.cache_dir, "cache_ids"), exist_ok=True)
        cache_id_path = os.path.join(args.cache_dir, "cache_ids", cache_id)
        with open(cache_id_path, "w") as f:
            f.write(cache_id)
        
        if args.copy_all:
            t0 = time.time()
            if nsynth_reps > 0:  # copy numpy nsynth data
                nt_cache_dir = os.path.join(args.cache_dir, "data", "nsynth-train")
                os.makedirs(nt_cache_dir, exist_ok=True)
                nsynth_train_folder = file_copy_no_overwrite(nsynth_train_folder, os.path.join(nt_cache_dir, chunks_folder))
 
                # nv_cache_dir = os.path.join(args.cache_dir, "data", "nsynth-valid")  # copy numpy nsynth data
                # os.makedirs(nv_cache_dir, exist_ok=True)
                # nsynth_valid_folder = file_copy_no_overwrite(nsynth_valid_folder, os.path.join(nv_cache_dir, chunks_folder))
            
            if maestro_reps > 0:  # copy maestro data
                mt_cache_dir = os.path.join(args.cache_dir, "data", "maestro-train")
                os.makedirs(mt_cache_dir, exist_ok=True)
                maestro_folder = file_copy_no_overwrite(maestro_folder, os.path.join(mt_cache_dir, chunks_folder))

            print(f"copy train data to cache_dir took {time.time() - t0:.0f}s", flush=True)

    # augmentations
    augmentations = None
    if args.augmentations or args.augment_nsynth or args.augment_vocals or args.augment_maestro:
        aug_dir = os.path.join(base_dir, "augmentation_data")
        if sum(args.augmentation_strengths) > 0:
            augmentations = get_parameterized_augmentations(aug_dir, args.augmentation_strengths, args.cache_dir, args.use_sox)
        else:
            augmentations = get_augmentations(aug_dir, args.cache_dir, args.use_sox)
    aug_nsynth = augmentations if args.augmentations or args.augment_nsynth else None
    aug_vocals = augmentations if args.augmentations or args.augment_vocals else None
    aug_maestro = augmentations if args.augmentations or args.augment_maestro else None

    # weighting
    wfunc = partialfunc(loudness_based_weighting, mitigate_nonpitched=args.mitigate_nonpitched, binarize=args.binarize_nsynth_weights) if args.weighting else None
    wfunc2 = uniform_weighting if args.weighting else None
    wfunc_m = args.maestro_weighting
    fn_target_times = partialfunc(get_target_times, input_size=trainer.model.input_size, hop_size=trainer.model.hop_size, sampling_rate=sr)

    # create dataloader and exclude samples outside of range. Note: the gpu-batching logic is in the train loop
    multi_proc = args.dataloader_workers > 0

    ns_label_i = "instrument_families.npy" if args.instrument_classification else 0
    voc_label_i = INSTRUMENT_FAM_STR2ID['vocal'] if args.instrument_classification else 0
    key_label_i = INSTRUMENT_FAM_STR2ID['keyboard'] if args.instrument_classification else 0
    collate_fn = collate_i if args.instrument_classification else collate

    y_templates = get_smoothed_target_templates(trainer.model, args.output_smoothing)
    target_fn = partialfunc(get_target_from_label, y_templates=y_templates, label_range=trainer.model.label_range, 
                            output_dim=trainer.model.output_dim, smoothing=args.output_smoothing)

    train_nsynth = NumpyDataset(nsynth_train_folder, sr, target_fn, aug_nsynth, aug_rampup, nsynth_reps, args.limit_files, wfunc, fn_target_times, label_i=ns_label_i)
    train_vocalset = NumpyDataset(vocalset_folder, sr, target_fn, aug_vocals, aug_rampup, vs_reps, args.limit_files, wfunc2, fn_target_times, mmap_mode=None, shared=multi_proc, label_i=voc_label_i)
    train_mir1k = NumpyDataset(mir1k_folder, sr, target_fn, aug_vocals, aug_rampup, mir1k_reps, args.limit_files, wfunc2, fn_target_times, mmap_mode=None, shared=multi_proc, label_i=voc_label_i)
    train_maestro = NumpyDataset(maestro_folder, sr, target_fn, aug_maestro, aug_rampup, maestro_reps, args.limit_files, wfunc_m, fn_target_times, label_i=key_label_i)

    train_data = torch.utils.data.ConcatDataset([train_nsynth, train_vocalset, train_mir1k, train_maestro])
    train_loader = DataLoader(train_data, batch_size=1, shuffle=True, num_workers=args.dataloader_workers, 
                              prefetch_factor=args.gpu_batch if multi_proc else 2, persistent_workers=multi_proc, collate_fn=collate_fn)
    
    valid_nsynth = NumpyDataset(nsynth_valid_folder, sr, target_fn, None, 0, 1, args.limit_files // 4, 
                                fn_target_times=fn_target_times, mmap_mode=None, label_i=ns_label_i)
    valid_loader = DataLoader(valid_nsynth, batch_size=args.gpu_batch, collate_fn=collate_fn)

    scheduler = None
    if args.scheduler != 'none':
        if args.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(trainer.optimizer, T_max=args.T_max, eta_min=args.eta_min)
        elif args.scheduler == 'cosine_wr':
            scheduler = CosineAnnealingWarmRestarts(trainer.optimizer, T_0=args.T_0, T_mult=args.T_mult, eta_min=args.eta_min)
        elif args.scheduler == 'linear':
            scheduler = LinearLR(trainer.optimizer, start_factor=args.start_factor, end_factor=args.end_factor, total_iters=args.epochs) 
            # TODO: change start factor and total iters when continueing training
        else:
            raise ValueError(f"Invalid scheduler: {args.scheduler}")

    os.makedirs(model_save_path, exist_ok=True)
    model_save_path = os.path.join(model_save_path, args.output)
    train_ll = (args.train_for_low_latency_min_s, args.train_for_low_latency_max_s, args.train_for_low_latency_prob)
    if args.instrument_classification:
        train_epochs_i(trainer, args.epochs, args.batch_size, loss_fn, args.output_smoothing, train_loader, # scheduler, 
                       args.gpu_batch, valid_loader, train_ll, model_save_path)
    else:
        train_epochs(trainer, args.epochs, args.batch_size, loss_fn, train_loader, scheduler, args.gpu_batch, 
                     valid_loader, train_ll, pruning, None, model_save_path)
    
    if args.cache_dir:
        print(f"removing cache ID file {cache_id_path}", flush=True)
        os.remove(cache_id_path)
        remaining_cache_dirs = os.listdir(os.path.join(args.cache_dir, "cache_ids"))
        if len(remaining_cache_dirs) == 0:
            print("no more cache dirs left - removing all temporary cache files", flush=True)
            shutil.rmtree(args.cache_dir)
        else:
            print(f"cache still in use: {remaining_cache_dirs}", flush=True)


if __name__ == "__main__":
    main()
