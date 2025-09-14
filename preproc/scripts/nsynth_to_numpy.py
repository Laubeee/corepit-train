"""
Divide NSynth into audio chunks and save as numpy arrays

Example:  (~ 40min)
python -m train.scripts.nsynth_to_numpy C:/projects/music_transcription/ --chunk_seconds 4.005 --sampling_rate 16000
"""

import time
import os
import argparse
from functools import partial as partialfunc
import tempfile

import numpy as np

from train.datasets import NSynthDataset, collate
from train.utils import  loudness_based_weighting

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("base_dir", type=str, help="base directory")
    p.add_argument("--chunk_seconds", type=float, default=4.0, help="chunk seconds")
    p.add_argument("--sampling_rate", type=int, default=16000, help="specify sampling rate")
    p.add_argument("--weighting", action="store_true", help="specify sampling rate")
    return(p.parse_args())

def main():
    args = cmdline_args()
    print(args)
    if args.weighting:
        print("ERROR: weighting is currently not yet implemented")
        return

    base_dir = os.path.abspath(args.base_dir)  # C:/projects/music_transcription
    subfolder = f"{args.chunk_seconds:.3f}s-chunks-at-{args.sampling_rate}hz"

    wfunc = None  # partialfunc(loudness_based_weighting, mitigate_nonpitched=args.mitigate_nonpitched) if args.weighting else None
    fn_target_times = None  # partialfunc(get_target_times, input_size=trainer.model.input_size, hop_size=trainer.model.hop_size, sampling_rate=trainer.model.sampling_rate)

    for subset in ["nsynth-train", "nsynth-valid", "nsynth-test"]:  # 
        folder = os.path.join(base_dir, "data", "NSynth", subset, "audio")
        metadata_path = os.path.join(base_dir, "data", "NSynth", subset, "examples.json")
        nsynth = NSynthDataset(folder, args.sampling_rate, None, 0, args.chunk_seconds, 0, wfunc, fn_target_times, metadata_path)
        # iterator = iter(nsynth)

        chunk_samples = int(np.ceil(args.chunk_seconds * args.sampling_rate))
        # n_weights = len(np.arange(0, chunk_samples+1, 512) / args.sampling_rate)  # NOTE: this is specific to the use weighting-func

        audio_mmap = np.memmap(tempfile.NamedTemporaryFile(), dtype=np.float32, mode="w+", shape=(len(nsynth), chunk_samples))  # load: X = np.memmap(file, dtype=np.float32, mode="r", shape=(r,c))
        labels = []
        instr_fams = []
        # weight_mmap = np.memmap(tempfile.NamedTemporaryFile(), dtype=np.float32, mode="w+", shape=(len(nsynth), n_weights))
        for i, (audio_list, label_list, weight_list, instr_fam_list) in enumerate(nsynth):
            audio_mmap[i] = audio_list[0]
            labels.append(label_list[0])
            instr_fams.append(instr_fam_list[0])

        # audio_mmap.flush()
        save_path = os.path.join(base_dir, "data", "NSynth", subset, subfolder)
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, "audio_chunks.npy"), audio_mmap)  # load: X = np.load("mmap-test2.npy", "r")
        np.save(os.path.join(save_path, "labels.npy"), np.stack(labels))
        np.save(os.path.join(save_path, "instrument_families.npy"), np.stack(instr_fams))
        # if weights.size > 0:
        #     np.save(os.path.join(save_path, "weights.npy"), weights)

if __name__ == "__main__":
    t0 = time.time()
    main()
    t = time.time() - t0
    print(f"{t:.1f}s = {t/60:.1f}m")  # ~9.8m / 35.4m (train)
