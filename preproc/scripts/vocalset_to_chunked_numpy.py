"""
Divide VocalSet into audio chunks and save as numpy arrays

Example:
python -m train.scripts.vocalset_to_chunked_numpy C:/projects/music_transcription/ --chunk_seconds 4.000 --sampling_rate 16000 --resampler soxr_vhq
"""

import time
import os
import argparse

import numpy as np

from train.datasets import VocalSetDataset, collate
from functools import partial as partialfunc
from train.model_utils import get_target_times


def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("base_dir", type=str, help="base directory")
    p.add_argument("--chunk_seconds", type=float, default=4, help="chunk seconds")
    p.add_argument("--sampling_rate", type=int, default=16000, help="specify sampling rate")
    p.add_argument("--resampler", choices=["resampy", "soxr", "soxr_qq", "soxr_lq", "soxr_mq", "soxr_hq", "soxr_vhq"], default="resampy", help="resampler method")
    return(p.parse_args())

def main():
    args = cmdline_args()
    print(args)
    # hidden_units = args.hidden_units if args.hidden_units else [512]  # default value for hidden_units  (for append option)

    base_dir = os.path.abspath(args.base_dir)  # C:/projects/music_transcription

    vocalset_wavfolder = os.path.join(base_dir, "data", "VocalSet", "VocalSet1.1", "FULL")
    vocalset_csvfolder = os.path.join(base_dir, "data", "VocalSet", "AnnotatedVocalSet", "raw1", "csv")

    folder = f"{args.chunk_seconds:.3f}s-chunks-at-{args.sampling_rate}hz"
    save_path = os.path.join(base_dir, "data", "VocalSet", folder)

    fn_target_times = partialfunc(get_target_times, input_size=400, hop_size=320, sampling_rate=args.sampling_rate)
    vocalset = VocalSetDataset(vocalset_wavfolder, vocalset_csvfolder, args.sampling_rate, chunk_seconds=args.chunk_seconds, 
                               fn_target_times=fn_target_times, resampler=args.resampler)

    os.makedirs(save_path, exist_ok=True)
    iterator = iter(vocalset)
    audios, labels, weights = collate([next(iterator) for _ in range(len(vocalset))])
    np.save(os.path.join(save_path, "audio_chunks.npy"), np.stack(audios))
    np.save(os.path.join(save_path, "labels.npy"), np.stack(labels))
    if len(weights) > 0:
        np.save(os.path.join(save_path, "weights.npy"), weights)

if __name__ == "__main__":
    t0 = time.time()
    main()
    t = time.time() - t0
    print(f"{t:.1f}s = {t/60:.1f}m")  # ~9.8m
