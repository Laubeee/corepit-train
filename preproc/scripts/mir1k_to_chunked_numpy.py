"""
Divide MIR-1K into audio chunks and save as numpy arrays

Example:
python -m train.scripts.mir1k_to_chunked_numpy C:/projects/music_transcription/ --chunk_seconds 4.000 --sampling_rate 16000 --resampler soxr_vhq
"""

import time
import os
import argparse
from functools import partial as partialfunc

import numpy as np

from train.datasets import Mir1kDataset, collate
from train.pitch_models import get_target_times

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
    mir1k_wavfolder = os.path.join(base_dir, "data", "MIR-1K", "Wavfile")
    mir1k_pitchfolder = os.path.join(base_dir, "data", "MIR-1K", "PitchLabel")

    folder = f"{args.chunk_seconds:.3f}s-chunks-at-{args.sampling_rate}hz"
    save_path = os.path.join(base_dir, "data", "MIR-1K", folder)

    fn_target_times = partialfunc(get_target_times, input_size=400, hop_size=320, sampling_rate=args.sampling_rate)
    mir1k = Mir1kDataset(mir1k_wavfolder, mir1k_pitchfolder, args.sampling_rate, None, args.chunk_seconds, 
                         fn_target_times=fn_target_times, resampler=args.resampler)

    os.makedirs(save_path, exist_ok=True)
    iterator = iter(mir1k)
    audios, labels, weights = collate([next(iterator) for _ in range(len(mir1k))])
    np.save(os.path.join(save_path, "audio_chunks.npy"), np.stack(audios))
    np.save(os.path.join(save_path, "labels.npy"), np.stack(labels))
    weights = np.stack(weights)
    if weights.size > 0:
        np.save(os.path.join(save_path, "weights.npy"), weights)

if __name__ == "__main__":
    t0 = time.time()
    main()
    t = time.time() - t0
    print(f"{t:.1f}s = {t/60:.1f}m")  # soxr_vhq: 25.2s
