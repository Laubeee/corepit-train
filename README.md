# COREPIT: A Convolutional Real-Time Pitch Tracker

Cite:
  S. Laube and B. Panos, “COREPIT: A Convolutional Real-Time Pitch
  Tracker”, in Extended Abstracts for the Late-Breaking Demo Session of
  the 26th Int. Society for Music Information Retrieval Conf., Daejeon,
  South Korea, 2025.

### Get started

- Install requirements.txt
- Download datasets (an automated download script does not yet exist):
  - NSynth
  - MAESTRO
  - MIR-1K
  - Annotated VocalSet
- (optional) download files for background noises and/or room impulse response data augmentations
  - resample using `preproc/scripts/resample_simple.py` as needed
- Prepare Datasets:
  - MAESTRO: to organize the dataset into train/validation/test folders with associated multipitch annotations, as well as resample it to mono (and if desired a custom sample-rate) use `maestro_resample`, e.g.: `python -m preproc.scripts.maestro_resample C:/projects/music_transcription/ --sampling_rate 16000 --resampler soxr_vhq`
  - (optional) to organize each training dataset in a single numpy file that stores uniformly sized audio chunks together with their target labels, use the `to_numpy` scripts
- Run training: `python -m train.scripts.retrain` / `python -m train.scripts.fine-tune` with the desired training options
