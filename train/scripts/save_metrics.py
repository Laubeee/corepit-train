"""
Extract metrics log and metrics graph of a trained model

Example:
python -m train.scripts.save_metrics C:/projects/music_transcription/models/d2v/model2/ finetune_d2v_v1.3_71e_trainer.pt
python -m train.scripts.save_metrics C:/projects/music_transcription/models/d2v/model2/ *  # use * as magic keyword to eval all in folder
"""

import os
import argparse

from matplotlib import pyplot as plt

from train.utils import plot_metrics_history, prettify_metrics_history
from train.pitch_models import ModelTrainer

def cmdline_args():
    # Make parser object
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # ArgumentDefaultsHelpFormatter adds info about default values
    p.add_argument("base_dir", type=str, help="base directory for loading the checkpoint and saving the plot")
    p.add_argument("checkpoint", type=str, help="name of the model checkpoint that we want to plot")
    return(p.parse_args())

def save_metrics(dir, checkpoint):
    trainer = ModelTrainer.load(os.path.join(dir, checkpoint))
    plot_metrics_history(trainer.logs)
    plt.savefig(os.path.join(dir, checkpoint.replace(".pt", "").replace(".tar", "") + ".png"))

    txt = prettify_metrics_history(trainer.logs)
    with open(os.path.join(dir, checkpoint.replace(".pt", "").replace(".tar", "") + ".log"), "w") as text_file:
        text_file.write(txt)

if __name__ == "__main__":
    args = cmdline_args()
    
    dir = os.path.abspath(args.base_dir)  # C:/projects/music_transcription
    if args.checkpoint == "*":
        for chkpt in [d for d in os.listdir(dir) if d.endswith((".pt", ".pt.tar"))]:
            save_metrics(dir, chkpt)
    else:
        save_metrics(dir, args.checkpoint)
    
