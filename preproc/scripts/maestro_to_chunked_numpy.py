"""
Divide MAESTRO into audio chunks and save as numpy array / sparse array

Example:
python -m train.scripts.maestro_to_chunked_numpy C:/projects/music_transcription/ --chunk_seconds 4.000 --sampling_rate 16000
"""

import time
import os
import argparse
from functools import partial as partialfunc
import tempfile

import numpy as np
from scipy.sparse import save_npz
from librosa import get_duration

from train.datasets import MaestroDataset
from train.pitch_models import get_target_times
from preproc.utils import multipitch_lists_to_sparse

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("base_dir", type=str, help="base directory")
    p.add_argument("--chunk_seconds", type=float, default=4, help="chunk seconds")
    p.add_argument("--sampling_rate", type=int, default=16000, help="specify sampling rate")
    p.add_argument("--width", type=int, default=400, help="specify input size (samples)")
    p.add_argument("--hop", type=int, default=320, help="specify hop size (samples)")
    return(p.parse_args())


# NOTE: we use a CSR matrix to store the pitches and velocities (weights) efficiently and easily back-transformable


def main():
    args = cmdline_args()
    print(args)
    # hidden_units = args.hidden_units if args.hidden_units else [512]  # default value for hidden_units  (for append option)

    base_dir = os.path.abspath(args.base_dir)  # C:/projects/music_transcription
    maestro_folder = os.path.join(base_dir, "data", "MAESTRO", f"maestro-v3.0.0-{args.sampling_rate}")
    if not os.path.exists(maestro_folder):
        raise ValueError(f"no pre-computed maestro data found with sample rate {args.sampling_rate} - use preproc.maestro_resample first")
    
    target_folder = f"{args.chunk_seconds:.3f}s-chunks-at-{args.sampling_rate}hz-w{args.width}-h{args.hop}"
    fn_target_times = partialfunc(get_target_times, input_size=args.width, hop_size=args.hop, sampling_rate=args.sampling_rate)

    for subset in ["train", "validation", "test"]:
        load_path = os.path.join(maestro_folder, subset)
        save_path = os.path.join(base_dir, "data", "MAESTRO", target_folder, subset)
        os.makedirs(save_path, exist_ok=True)
        maestro = MaestroDataset(load_path, args.sampling_rate, fn_target_times, None, 0, args.chunk_seconds)

        chunk_samples = int(np.ceil(args.chunk_seconds * args.sampling_rate))
        rows = 0
        for file in [f for f in os.listdir(load_path) if f.endswith(".wav")]:
            duration = get_duration(path=os.path.join(load_path, file))  # sr, audio = wavfile.read(os.path.join(load_path, file))
            rows += int(np.ceil(duration/args.chunk_seconds))
        audio_mmap = np.memmap(tempfile.NamedTemporaryFile(), dtype=np.float32, mode="w+", shape=(rows, chunk_samples))  # load: X = np.memmap(file, dtype=np.float32, mode="r", shape=(r,c))
        row = 0
        pitches, velocities = [], []
        for audios, labels, weights in maestro:
            audio_mmap[row:row+len(audios)] = audios
            row += len(audios)
            pitches += [arr for ls in labels for arr in ls]
            velocities += [arr for ws in weights for arr in ws]
        
        np.save(os.path.join(save_path, "audio_chunks.npy"), audio_mmap)  # load: X = np.load("mmap-test2.npy", "r")
        save_npz(os.path.join(save_path, "pitches_weights.npz"), multipitch_lists_to_sparse(pitches, velocities), compressed=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    t = time.time() - t0
    print(f"{t:.1f}s = {t/60:.1f}m")  # 18.9m 1.7m, 1.9m / 21.9m
