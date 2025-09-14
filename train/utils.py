import os
import shutil
from pathlib import Path
import time

import numpy as np
import librosa
from scipy.stats import hmean
from matplotlib import pyplot as plt

import audiomentations as am

from preproc.utils import convert_samples_to_float32


def plot_metrics_history(logs, figsize=(12,4), metrics=["loss", "acc"], colors="rgbc"):
    plt.figure(figsize=figsize)
    x = range(1, 1+max([len(logs[k]) for k in logs]))
    for graph_idx, m in enumerate(metrics):
        keys = [l for l in logs if m in l]
        plt.subplot(1, len(metrics), graph_idx+1)
        for data_idx, k in enumerate(keys):
            # draw main line
            color = colors[data_idx]
            label = "_".join([e for e in k.split("_")])
            plt.plot(x, logs[k] + [None] * (len(x) - len(logs[k])), label=label, c=color)
            
            # draw dotted line for interpolated values
            if None in logs[k]:
                iv = _interpolate_nans(logs[k])
                plt.plot(x, np.concatenate((iv, [np.nan] * (len(x) - len(iv)))), c=color, ls=":")
            
            # draw X-marks at global min/max
            amin, amax = np.nanargmin(np.array(logs[k], dtype=np.float64)), np.nanargmax(np.array(logs[k], dtype=np.float64))
            plt.plot(x[amin], logs[k][amin], c=color, marker="x")
            plt.plot(x[amax], logs[k][amax], c=color, marker="x")
            
        plt.title(m)
        plt.xlabel("epoch")
        plt.ylabel(m)
        plt.grid(which="both")  # gridlines
        plt.legend()
    # plt.show()


def prettify_metrics_history(logs):
    lengths = {}
    best = {}
    epochs = max([len(logs[k]) for k in logs])

    txt = "Epo     time elapsed"
    for k in logs:
        if k in ["time", "elapsed"]:
            continue
        lengths[k] = max([len(f"{e:.4f}") for e in logs[k] if e is not None] + [len(k)])
        txt += f" {k:>{lengths[k]}}"
        best[k] = 1e9 if "loss" in k else 0
    txt += "\n"

    for e in range(epochs):
        time_str = logs["time"][e] if ("time" in logs and logs["time"][e] is not None) else "-"
        elapsed_str = (str(round(logs["elapsed"][e])) + 's') if ("elapsed" in logs and logs["elapsed"][e] is not None) else "-"
        txt += f"{e+1:>3} {time_str:>8} {elapsed_str:>7}"
        for k in logs:
            if k in ["time", "elapsed"]:
                continue
            val = None if len(logs[k]) <= e else logs[k][e]
            if val is None:
                txt += " " * (lengths[k] + 1)
                continue

            if "loss" in k:
                if val < best[k]:
                    best[k] = val
                    txt += f" {f'+{val:.4f}':>{lengths[k]}}"
                else:
                    txt += f" {val:>{lengths[k]}.4f}"
            elif "time" not in k and "elapsed" not in k:  # score
                if val > best[k]:
                    best[k] = val
                    txt += f" {f'+{val*100:.2f}':>{lengths[k]}}"
                else:
                    txt += f" {val*100:>{lengths[k]}.2f}"
        txt += "\n"
    return txt


def _interpolate_nans(values):
    """ linearly interpolates missing values in array """
    v = np.array(values, dtype=np.float64)
    nans = np.isnan(v)
    ok = ~nans
    x = nans.ravel().nonzero()[0]  # x coordinates where to evaluate
    xp = ok.ravel().nonzero()[0]  # given x coordinates
    fp = v[ok]  # given values    
    v[x] = np.interp(x, xp, fp, np.nan, np.nan)  # fill leading and trailing with np.nan / could also crop with x = x[xp[0]:xp[-1]]  # crop leading and trailing nans
    return v


def loudness_based_weighting(audio, sr, target_times, mitigate_nonpitched=False, binarize=False):
    """
    returns: NDarray with shape (time, 1) to weigh the target over time
    """
    if np.all(audio == 0):
        if isinstance(target_times, list):
            return [np.zeros((len(tt), 1)) for tt in target_times]
        return np.zeros((len(target_times), 1))

    if audio.dtype != np.float32:  # not audio.dtype.name.startswith("float"):
        audio = convert_samples_to_float32(audio)
    S = np.abs(librosa.stft(audio, n_fft=2048))
    db = librosa.amplitude_to_db(S, ref=S.max(), top_db=100) + 100
    
    rms = librosa.feature.rms(S=S).squeeze()
    rms_scaled = (rms / rms.max())**0.1 if rms.max() > 0 else rms*0

    db_mean = db.mean(axis=0) / 100
    db_max = db.max(axis=0) / 100
    db_diff = np.maximum(db_max - db_mean, 0)  # avoid rounding errors to result in negative value

    hmean_db_diff_rms_scaled = hmean([db_diff, rms_scaled])
    min_filter = np.pad(np.minimum.accumulate(hmean_db_diff_rms_scaled[80:]), (80,0), constant_values=1.0)
    hmean_min_filtered = np.minimum(hmean_db_diff_rms_scaled, min_filter)

    # check for grossly invalid files (only a tick in the beginning or straight up white noise)
    if mitigate_nonpitched:
        count = (hmean_min_filtered > 0.5).sum()
        count_high = (hmean_min_filtered > 0.8).sum()

        min_filter = np.pad(np.minimum.accumulate(db_diff[30:]), (30,0), constant_values=1.0)
        db_diff_min_filtered = np.minimum(db_diff, min_filter)
        count_spectral = (db_diff_min_filtered > 0.5).sum()
        count_high_spectral = (db_diff_min_filtered > 0.8).sum()

        db_diff_norm = db_diff - 10*db_diff_min_filtered.mean()**2
        min_filter = np.pad(np.minimum.accumulate(db_diff_norm[30:]), (30,0), constant_values=1.0)
        db_diff_norm_filtered = np.minimum(db_diff_norm, min_filter)
        count_norm = (db_diff_norm_filtered > 0.1).sum()
        count_high_norm = (db_diff_norm_filtered > 0.6).sum()

        if count < 10 and count_high < 3 and count_spectral < 10 and count_high_spectral < 3 and count_norm < 15 and count_high_norm == 0:
            # hmean_min_filtered = hmean_min_filtered**3  # weights are between 0..1 so small weights will become almost 0 while high are only slightly reduced
            hmean_min_filtered = np.maximum(db_diff - db_diff.mean(), 0) ** 2

    if binarize:
        hmean_min_filtered = (hmean_min_filtered > (binarize if isinstance(binarize, float) else 0.5)).astype(np.float32)

    # TODO: proper interpolation based on times (or percentages) provided by the model
    times = np.arange(0, len(audio)+1, 512) / sr
    if target_times is None:
        return hmean_min_filtered
    if isinstance(target_times, list):
        return [np.expand_dims(np.interp(tt, times, hmean_min_filtered), -1) for tt in target_times]
    return np.expand_dims(np.interp(target_times, times, hmean_min_filtered), -1)  # same as torch unsqueeze(-1)


def uniform_weighting(audio, sr, target_times):
    if isinstance(target_times, list):
        return [np.ones((len(tt), 1)) for tt in target_times]
    return np.ones((len(target_times), 1))  # np.expand_dims(np.ones(len(target_times)), -1)


# def _touch_all_files(path):
#     path = Path(path)
#     if path.is_file():
#         path.touch()
#     else:
#         for file_path in path.rglob("*"): # rglob recursively finds files
#             if file_path.is_file():
#                 file_path.touch() # pathlib's touch method


def file_copy_no_overwrite(src_dir, dst_dir):
    if not os.path.exists(src_dir):
        raise FileNotFoundError(f"Source folder '{src_dir}' does not exist.")
    
    def ignore_existing(src, names):
        ignored_names = set()
        dst = os.path.join(dst_dir, os.path.relpath(src, src_dir))
        for name in names:
            path = os.path.join(dst, name)
            if os.path.exists(path) and os.path.isfile(path):
                ignored_names.add(name)
                Path(path).touch()
        return ignored_names  # set(name for name in names if os.path.exists(os.path.join(dst, name)))
    
    return shutil.copytree(src_dir, dst_dir, ignore=ignore_existing, dirs_exist_ok=True)


def get_parameterized_augmentations(augmentation_dir, augmentation_strengths, cache_dir=None, use_sox=False):
    """ build augmentation pipeline based on parameterized values. Augmentation strength values relate to:
    pitch-shift [midi, p], white noise [dB, p], colored noise [dB, p], bgnoise [dB, p], reverb [p], clipping [percentile, p], EQ [p], pass-filters [p], tanh [p]
    """
    print(f"initializing augmentations with strengths: {augmentation_strengths}", flush=True)
    ps_midi, ps_p, wn_db, wn_p, cn_db, cn_p, bgn_db, bgn_p, rir_p, clip_perc, clip_p, eq_p, passf_p, tanh_p = augmentation_strengths
    
    if rir_p > 0:
        rir_folder = "room_impulse_responses-16000"
        rir_path = os.path.join(augmentation_dir, rir_folder)
    
    if bgn_p > 0:
        bgnoise_folders = ["background_noises-16000", "ESC-50-16000-unpitched"]
        bgnoise_paths = [os.path.join(augmentation_dir, f) for f in bgnoise_folders]

    if (rir_p > 0 or bgn_p > 0) and cache_dir:
        t0 = time.time()
        aug_cache_dir = os.path.join(cache_dir, "augmentations")
        os.makedirs(aug_cache_dir, exist_ok=True)
        if rir_p > 0:
            rp2 = os.path.join(aug_cache_dir, rir_folder)
            rir_path = file_copy_no_overwrite(rir_path, rp2)
        if bgn_p > 0:
            bp2 = []
            for f in bgnoise_folders:
                dst = os.path.join(aug_cache_dir, f)
                file_copy_no_overwrite(os.path.join(augmentation_dir, f), dst)
                bp2.append(dst)
            bgnoise_paths = bp2
        print(f"copy augmentation data to cache_dir took {time.time() - t0:.0f}s", flush=True)
    
    augs = []
    if ps_p > 0:
        if use_sox:
            from train.sox_pitch_shift import SoxPitchShift
            augs.append(SoxPitchShift(min_semitones=-ps_midi, max_semitones=ps_midi, p=ps_p))
        else:
            augs.append(am.PitchShift(min_semitones=-ps_midi, max_semitones=ps_midi, p=ps_p))  # 0.5, 0.5 -> some papers used only 0.1 shift, CREPE used 2.0 @ p=0.8
    if rir_p > 0:
        augs.append(am.ApplyImpulseResponse(ir_path=rir_path, p=rir_p))  # 0.5
    if bgn_p > 0:
        augs.append(  # 15-50, 0.5  (default range for bgnoise is 3-30)
            am.AddShortNoises(sounds_path=bgnoise_paths, min_snr_db=bgn_db, max_snr_db=40.0, 
                              noise_rms="relative_to_whole_input", min_time_between_sounds=0.5, 
                              max_time_between_sounds=6.0, min_fade_in_time=0.05, max_fade_in_time=0.5, 
                              min_fade_out_time=0.05, max_fade_out_time=0.5, p=bgn_p),  # include_silence_in_noise_rms_estimation=False,   30 dB (1000 times lower) faint, 40 dB pretty hard to imperceptible, 50 dB definitely inaudible
        )
    if clip_p > 0:
        augs.append(am.ClippingDistortion(max_percentile_threshold=clip_perc, p=clip_p))  # 20, 0.3
    if cn_p > 0:
        augs.append(  # 15-45 (default 5-40)
            am.AddColorNoise(min_snr_db=cn_db, max_snr_db=40.0, min_f_decay=-6.0, max_f_decay=6.0, p=cn_p, p_apply_a_weighting=0.2, n_fft=128)
        )
    if wn_p > 0:
        augs.append(am.AddGaussianSNR(min_snr_db=wn_db, max_snr_db=40.0, p=wn_p))  # 15-45 (default 5-40) 

    if eq_p > 0:
        augs.append(am.SevenBandParametricEQ(p=eq_p))  # combination of low-shelf, hight-shelf and 5 peaking filters
    
    if passf_p > 0:
        augs.append(am.OneOf([
            am.LowPassFilter(300, 2000, p=1.0),
            am.HighPassFilter(50, 1000, p=1.0),
            am.BandPassFilter(300, 1500, 1.0, 1.99, p=1.0),
            am.BandStopFilter(10, 8000, 0.5, 1.0, p=1.0),
        ], p=passf_p))
    
    if tanh_p > 0:
        augs.append(am.TanhDistortion(p=tanh_p))
    
    return am.Compose(augs, p=1.0)

def get_augmentations(augmentation_dir, cache_dir=None, use_sox=False):
    print("initializing default augmentations", flush=True)
    # apply random augmentations on them (pitch, reverb, [bg noise], [compress(contrast)], [pink noise])
    rir_folder = "room_impulse_responses-16000"
    bgnoise_folders = ["background_noises-16000", "ESC-50-16000-unpitched"]
    
    rir_path = os.path.join(augmentation_dir, rir_folder)
    bgnoise_paths = [os.path.join(augmentation_dir, f) for f in bgnoise_folders]

    if cache_dir:
        t0 = time.time()
        aug_cache_dir = os.path.join(cache_dir, "augmentations")
        os.makedirs(aug_cache_dir, exist_ok=True)
        rp2 = os.path.join(aug_cache_dir, rir_folder)
        file_copy_no_overwrite(rir_path, rp2)
        rir_path = rp2
        bp2 = []
        for f in bgnoise_folders:
            dst = os.path.join(aug_cache_dir, f)
            file_copy_no_overwrite(os.path.join(augmentation_dir, f), dst)
            bp2.append(dst)
        bgnoise_paths = bp2
        print(f"copy augmentation data to cache_dir took {time.time() - t0:.0f}s", flush=True)
    
    if use_sox:
        from train.sox_pitch_shift import SoxPitchShift
        pitch_shift = SoxPitchShift(min_semitones=-0.5, max_semitones=0.5, p=0.5)
    else:
        pitch_shift = am.PitchShift(min_semitones=-0.5, max_semitones=0.5, p=0.5)
    
    return am.Compose([
        pitch_shift,
        am.ApplyImpulseResponse(ir_path=rir_path, p=0.5),
        # am.AddBackgroundNoise(sounds_path=bgnoise_path, min_snr_db=15.0, max_snr_db=50.0, p=0.5),
        am.AddShortNoises(sounds_path=bgnoise_paths, min_snr_db=15.0, max_snr_db=50.0, noise_rms="relative_to_whole_input", min_time_between_sounds=0.5, max_time_between_sounds=6.0, min_fade_in_time=0.05, max_fade_in_time=0.5, min_fade_out_time=0.05, max_fade_out_time=0.5, p=0.5),  # include_silence_in_noise_rms_estimation=False,
        am.ClippingDistortion(max_percentile_threshold=20, p=0.3),  # compression
        am.Gain(min_gain_db=-3.0, max_gain_db=6.0, p=0.5),
        am.AddColorNoise(min_snr_db=15.0, max_snr_db=45.0, min_f_decay=-6.0, max_f_decay=6.0, p=0.3, p_apply_a_weighting=0.0, n_fft=128),
        am.Clip(p=1.0),  # clip values to 1 (may not be the case after gain)
    ], p=1.0)

    # Low/Hight/Band Pass/Stop Filter?
    # SevenBandParametricEQ
    # GainTransition (fade-in / fade-out)

    # TanhDistortion  -- sometimes used for guitar distortion
