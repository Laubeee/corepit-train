from __future__ import annotations

import os
import warnings
import csv
import json
import numpy as np
import mmap
from scipy.io import wavfile
from scipy.sparse import load_npz
import torch
import torch.utils
import torch.utils.data

import ctypes
import multiprocessing as mp
from intervaltree import IntervalTree

from audiomentations.augmentations.pitch_shift import PitchShift

from train.sox_pitch_shift import SoxPitchShift
from preproc.utils import convert_samples_to_float32, multipitch_sparse_to_lists
from train.dataset_utils import convert_hz2midi, resample_freqs, resample_audio


INSTRUMENT_FAMILIES = {0: None, 1: "bass", 2: "brass", 3: "flute", 4: "guitar", 5: "keyboard", # keyboard seems to include piano, while mallets are xylophones etc.,
                        6: "mallet", 7: "organ", 8: "reed", 9: "string", 10: "synth_lead", 11: "vocal"}  # strings are violin/cello etc., synth lead only exists in train
INSTRUMENT_FAM_STR2ID = {None: 0, 'bass': 1, 'brass': 2, 'flute': 3, 'guitar': 4, 'keyboard': 5,
                         'mallet': 6, 'organ': 7, 'reed': 8, 'string': 9, 'synth_lead': 10, 'vocal': 11}


def collate(batch):
    return [e for b in batch for e in b[0]], [e for b in batch for e in b[1]]


def collate_i(batch):
    return [e for b in batch for e in b[0]], [e for b in batch for e in b[1]], [e for b in batch for e in b[2]]


class NSynthDataset(torch.utils.data.Dataset):
    def __init__(self, folder, sampling_rate, augmentations=None, n_rampup_augm=0, chunk_seconds=0, limit_files=0, wfunc=None, fn_target_times=None, metadata_path="", resampler="resampy"):
        self.folder = folder
        self.sampling_rate = sampling_rate
        self.augmentations = augmentations
        self.n_rampup_augm = n_rampup_augm  # number of epochs where augmentations are partially ignored (with decreasing likelihood)
        self.chunk_seconds = chunk_seconds
        self.wfunc = wfunc
        self.get_target_times = fn_target_times
        self.resampler = resampler.upper()

        self.files = os.listdir(folder)[-limit_files:]  # [f for f in os.listdir(folder) if label_range[0] <= int(f.split("-")[1]) <= label_range[1]][-limit_files:]
        self.targets = [int(f.split("-")[1]) for f in self.files]
        if metadata_path:
            with open(os.path.join(folder, metadata_path), "r") as f:
                metadata = json.load(f)
        self.instr_fams = [metadata[f.rsplit(".", 1)[0]]["instrument_family"] + 1 for f in self.files] if metadata_path else []

        self.epoch = mp.Value('i', 0)  # see https://docs.python.org/3/library/array.html
    
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        returns:
          audio: audio of loaded file
          targets: label (with adjusted pitch if shift was applied)
          weights: NDarray with shape (time, 1) to weigh the target over time
        """
        sr, audio = wavfile.read(os.path.join(self.folder, self.files[idx]))
        audio = convert_samples_to_float32(audio)
        audio = resample_audio(audio, sr, self.sampling_rate, self.resampler)
        
        weights = [[]]

        if self.chunk_seconds > 0:
            # pad to match chunk size
            chunk_samples = int(np.ceil(self.chunk_seconds * self.sampling_rate))
            remainder = len(audio) % chunk_samples
            if remainder > 0:
                missing = chunk_samples - remainder
                before = np.random.randint(missing)
                audio = np.pad(audio, (before, missing-before))
                
                if self.wfunc:
                    target_times = [self.get_target_times(chunk_samples) + (i*self.chunk_seconds) for i in range(int(round(len(audio) / chunk_samples)))]
                    weights = self.wfunc(audio, self.sampling_rate, target_times)

                # TODO: adjust labels to 0 before and after? (or does weighting take care of it..)   # track_times = track['times'] + (before / self.model.sampling_rate)
                audio = [audio[i:i+chunk_samples] for i in range(0, len(audio), chunk_samples)]
            else:
                if self.wfunc:
                    weights = [self.wfunc(audio, self.sampling_rate, self.get_target_times(len(audio)))]
                audio = [audio]
        else:       
            if self.wfunc:
                weights = [self.wfunc(audio, self.sampling_rate, self.get_target_times(len(audio)))]
            audio = [audio] 

        if self.augmentations and np.random.rand() * self.n_rampup_augm <= self.epoch.value:
            audio_augmented, labels_shifted = [], []
            for audio_chunk in audio:
                # with warnings.catch_warnings():  # py 3.11 -> with warnings.catch_warnings(action="ignore"):
                #     warnings.simplefilter("ignore", category=UserWarning)
                #     # warning A: ...\3-142593-A-38.wav had to be resampled from 44100 Hz to 16000 Hz. This hurt execution time.
                #     # warning B: The file ...\5-218494-A-22.wav is too silent to be added as noise. Returning the input unchanged.
                #     augmented = self.augmentations(audio, self.sampling_rate)
                augmented = self.augmentations(audio_chunk, self.sampling_rate)
                t0 = self.augmentations.transforms[0]  # get parameters of pitch_shift (first in augmentation pipeline)
                pitch_shift = t0.parameters['num_semitones'] if isinstance(t0, (PitchShift, SoxPitchShift)) and t0.parameters['should_apply'] else 0.0
                audio_augmented.append(augmented)
                labels_shifted.append(self.targets[idx] + pitch_shift)
            
            if self.instr_fams:
                return audio_augmented, labels_shifted, weights, [self.instr_fams[idx]]*len(labels_shifted)
            return audio_augmented, labels_shifted, weights

        if self.instr_fams:
            return audio, [self.targets[idx]], weights, [self.instr_fams[idx]]
        return audio, [self.targets[idx]], weights


class MaestroDataset(torch.utils.data.Dataset):
    def __init__(self, folder, sampling_rate, fn_target_times, augmentations=None, n_rampup_augm=0, chunk_seconds=0, limit_files=0, weights=True, resampler="resampy"):
        self.folder = folder
        self.sampling_rate = sampling_rate
        self.augmentations = augmentations
        self.n_rampup_augm = n_rampup_augm  # number of epochs where augmentations are partially ignored (with decreasing likelihood)
        self.chunk_seconds = chunk_seconds
        self.weights = weights
        self.get_target_times = fn_target_times
        self.resampler = resampler.upper()

        self.xy_tuples = []  # NOTE: we do not support training with raw files. You should re-sample audio and pre-process the midi files
        for file in [f for f in os.listdir(self.folder) if f.endswith(".wav")][-limit_files:]:
            csv_path = os.path.join(self.folder, file.replace(".wav", ".csv"))
            note_data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(2,3,0,1))  # rearrange (pitch, velocity, start, end) -> (start, end, pitch, velocity)

            itree = IntervalTree()
            # IntervalTree.from_tuples([(row["start"], row["end"], row["pitch"]) for i,row in notes.iterrows()])
            for row in note_data:  # row in notes_data
                itree.addi(row[0], row[1], (row[2], row[3]))  # start, end, (pitch, velocity)
            self.xy_tuples.append((file, itree))

        self.epoch = mp.Value('i', 0)  # see https://docs.python.org/3/library/array.html
    
    def __len__(self):
        return len(self.xy_tuples)

    def __getitem__(self, idx):
        """
        returns:
          audio: audio of loaded file
          targets: label (with adjusted pitch if shift was applied)
          weights: NDarray with shape (time, 1) to weigh the target over time
        """
        file, itree = self.xy_tuples[idx]
        sr, audio = wavfile.read(os.path.join(self.folder, file))
        audio = convert_samples_to_float32(audio)
        audio = resample_audio(audio, sr, self.sampling_rate, self.resampler)

        time_shift = 0
        if self.chunk_seconds > 0:
            # pad to match chunk size
            chunk_samples = int(np.ceil(self.chunk_seconds * self.sampling_rate))
            remainder = len(audio) % chunk_samples
            if remainder > 0:
                missing = chunk_samples - remainder
                before = np.random.randint(missing)
                audio = np.pad(audio, (before, missing-before))
                time_shift = before / self.sampling_rate
            
            audio = [audio[i:i+chunk_samples] for i in range(0, len(audio), chunk_samples)]
            # multipitches = [[np.array([interval.data[0] for interval in itree[t]]) for t in self.get_target_times(len(audio_chunk)) - time_shift + (i*self.chunk_seconds)] for i, audio_chunk in enumerate(audio)]
            multipitches, weights = [], []
            for i, audio_chunk in enumerate(audio):
                mp_chunk, w_chunk = [], []
                for t in self.get_target_times(len(audio_chunk)) - time_shift + (i*self.chunk_seconds):
                    pitch_velocity = np.array([interval.data for interval in itree[t]]).reshape((-1, 2))
                    mp_chunk.append(pitch_velocity[:,0])
                    w_chunk.append(pitch_velocity[:,1])
                multipitches.append(mp_chunk)
                weights.append(w_chunk)
        else:       
            # multipitches = [[np.array([interval.data[0] for interval in itree[t]]) for t in self.get_target_times(len(audio))]]
            multipitches, weights = [], []
            for t in self.get_target_times(len(audio)):
                pitch_velocity = np.array([interval.data for interval in itree[t]]).reshape((-1, 2))
                multipitches.append(pitch_velocity[:,0])
                weights.append(pitch_velocity[:,1])
            audio, multipitches, weights = [audio], [multipitches], [weights]

        if not self.weights:
            weights = [[]]

        if self.augmentations and np.random.rand() * self.n_rampup_augm <= self.epoch.value:
            audio_augmented, labels_shifted = [], []
            for audio_chunk, multipitch_chunk in zip(audio, multipitches):
                augmented = self.augmentations(audio_chunk, self.sampling_rate)
                t0 = self.augmentations.transforms[0]  # get parameters of pitch_shift (first in augmentation pipeline)
                pitch_shift = t0.parameters['num_semitones'] if isinstance(t0, (PitchShift, SoxPitchShift)) and t0.parameters['should_apply'] else 0.0
                audio_augmented.append(augmented)
                labels_shifted.append([mp + pitch_shift for mp in multipitch_chunk])
            
            return audio_augmented, labels_shifted, weights

        return audio, multipitches, weights


class BaseVocalDataset(torch.utils.data.Dataset):
    def __init__(self, wavfolder, annotationfolder, sampling_rate, augmentations=None, chunk_seconds=0, limit_files=0, wfunc=None, fn_target_times=None, resampler="resampy"):
        self.folder = wavfolder
        self.sampling_rate = sampling_rate
        self.augmentations = augmentations
        self.chunk_seconds = chunk_seconds
        self.wfunc = wfunc
        self.get_target_times = fn_target_times
        self.resampler = resampler.upper()

        self.tracks = self._create_tracks(annotationfolder, limit_files)
    
    def _create_tracks(self, annotationfolder, limit_files):
        raise NotImplementedError()
    
    def _get_audio(self, file):
        return wavfile.read(os.path.join(self.folder, file))
    
    def __len__(self):
        return len(self.tracks)

    def __getitem__(self, idx):
        """
        returns:
          audio: audio of loaded file
          targets: label (with adjusted pitch if shift was applied)
          weights: NDarray with shape (time, 1) to weigh the target over time
        """
        track = self.tracks[idx]
        sr, audio = self._get_audio(track['file'])
        audio = convert_samples_to_float32(audio)
        audio = resample_audio(audio, sr, self.sampling_rate, self.resampler)
        
        if self.chunk_seconds > 0:
            # pad to match chunk size
            chunk_samples = int(np.ceil(self.chunk_seconds * self.sampling_rate))
            remainder = len(audio) % chunk_samples
            if remainder > 0:  # zero-padding
                missing = chunk_samples - remainder
                before = np.random.randint(missing)
                audio = np.pad(audio, (before, missing-before))
                track_times = track['times'] + (before / self.sampling_rate)
            else:
                track_times = track['times']
            
            audio = [audio[i:i+chunk_samples] for i in range(0, len(audio), chunk_samples)]
            f0_midi = [resample_freqs(track['f0_midi'], track_times, self.get_target_times(len(audio_chunk)) + (i*self.chunk_seconds)) for i, audio_chunk in enumerate(audio)]
        else:
            target_times = self.get_target_times(len(audio))
            f0_midi = [resample_freqs(track['f0_midi'], track['times'], target_times)]
            audio = [audio]
        
        weights = [[]]
        if self.wfunc:
            weights = [self.wfunc(a, self.sampling_rate, self.get_target_times(len(audio))) for a in audio]

        if self.augmentations:
            audio_augmented, f0_shifted = [], []
            for audio_chunk, f0_chunk in zip(audio, f0_midi):
                augmented = self.augmentations(audio_chunk, self.sampling_rate)
                t0 = self.augmentations.transforms[0]  # get parameters of pitch_shift (first in augmentation pipeline)
                pitch_shift = t0.parameters['num_semitones'] if isinstance(t0, (PitchShift, SoxPitchShift)) and t0.parameters['should_apply'] else 0.0
                audio_augmented.append(augmented)
                f0_shifted.append(f0_chunk + pitch_shift)
            
            return audio_augmented, f0_shifted, weights

        return audio, f0_midi, weights


class VocalSetDataset(BaseVocalDataset):
    def _create_tracks(self, csvfolder, limit_files):
        """ Create tracks of wavfile-paths + f0-annotations """
        wavfiles = []
        for folder, subfolders, files in os.walk(os.path.abspath(self.folder)):
            # NOTE: m9_caro_vibrato appears twice, the annotated file seems to refer to the version that is located in "male8" folder
            wavfiles += [os.path.join(folder, f) for f in files if f.endswith(".wav") and (f != "m9_caro_vibrato.wav" or f"{os.sep}male8{os.sep}" in folder)]
        wavmapping = { wf.split(os.sep)[-1][:-4]:wf for wf in wavfiles }

        # read annotations
        csvfiles = []
        for folder, subfolders, files in os.walk(os.path.abspath(csvfolder)):
            csvfiles += [os.path.join(folder, f) for f in files if f.endswith(".csv")]
        csvfiles = csvfiles[-limit_files:]

        tracks = []
        for f in csvfiles:
            # read csv..
            with open(f, newline='') as csvfile:
                reader = csv.reader(csvfile, delimiter=',')
                next(reader)  # skip header
                times, f0 = [], []
                #amplitude = []
                noteActive, noteTransition = [], []
                isOn, isTransition = False, False
                for row in reader:
                    times.append(float(row[0]))
                    f0.append(float(row[1]))
                    # amplitude.append(float(row[2]))  # not needed

                    # mark all frames whether a note is active and whether it is a note transition
                    onset = row[3].strip()
                    offset = bool(row[4].strip())
                    transition = bool(row[5].strip())
                    if onset and offset and f0[-1] == 0.0:
                        onset = False
                    # assert (not onset or not offset or transition) any combination of onset/offset/transition seems to occur.
                    assert (not transition) or onset or offset  # if transition is set either onset or offset must also be set
                    if onset:
                        isOn = True
                        if transition:
                            isTransition = True
                    noteActive.append(isOn)
                    noteTransition.append(isTransition)
                    if offset:
                        isOn = False
                        if transition:
                            isTransition = False
            
            # transform to numpy arrays
            times = np.array(times, dtype=np.float32)
            f0 = np.array(f0, dtype=np.float32)
            noteActive = np.array(noteActive, dtype=np.bool_)
            noteTransition = np.array(noteTransition, dtype=np.bool_)
            
            # correct times if needed
            key = f.split(os.sep)[-1][:-4]
            sr, audio = wavfile.read(wavmapping[key])
            duration = len(audio) / sr
            if np.abs((times[1:] - times[:-1]) - times[1]).max() > 0.001:  # assume time grid is equally spaced
                x = (times[1:] - times[:-1])
                y = np.arange(len(x))[x - times[1] > 0.01]
                warnings.warn(f"VocalSetDataset: {f.split(os.sep)[-1]} grid may not be equally spaced at rows {y} with max jump of {x.max()/times[1]}", UserWarning)
            if abs(duration - times[-1]) >= 0.1:
                times /= 2
            assert abs(duration - times[-1]) < times[1] or (abs(duration - times[-1]) < 0.1 and f0[-1] == 0)

            f0_midi = convert_hz2midi(f0)
            
            # tracks.append({
            #     'file': wavmapping[key],
            #     'times': times,
            #     'f0_midi': f0_midi,
            #     'note': noteActive,
            #     'transition': noteTransition,
            # })
            
            tracks.append({
                'file': wavmapping[key],
                'times': times,
                'f0_midi': f0_midi,
            })
        return tracks


class Mir1kDataset(BaseVocalDataset):
    def _create_tracks(self, pitchfolder, limit_files):
        """ Create tracks of wavfile-paths + f0-annotations """

        wavfiles = os.listdir(self.folder)[-limit_files:]
        pitchfiles = os.listdir(pitchfolder)[-limit_files:]  # wavfiles[n] corresponds to pitchfiles[n]

        tracks = []
        for i in range(len(wavfiles)):
            # read annotation, transform to numpy arrays
            with open(os.path.join(pitchfolder, pitchfiles[i]), "r") as f:
                f0_midi = np.array([float(l) for l in f.readlines()], dtype=np.float32)
            times = np.arange(len(f0_midi), dtype=np.float32)*0.02 + 0.02  # NOTE: "The length and the shift of the frame are 40 ms and 20 ms, respectively" (https://zenodo.org/records/3532216)
            
            tracks.append({
                'file': wavfiles[i],
                'times': times,
                'f0_midi': f0_midi,
            })
        return tracks
    
    def _get_audio(self, file):
        # override to only get the voice channel
        sr, audio = wavfile.read(os.path.join(self.folder, file))
        return sr, audio[:,1]


class NumpyDataset(torch.utils.data.Dataset):
    """ Dataset that was preprocessed and stored with the specified sampling rate in float32 format.
    Expects the files "audio_chunks.npy" and either "labels.npy" or "pitches_weights.npz" to be present
    in the specified folder. With "labels.npy", the model can optionally load a weights file "weights.npy"
    """
    # TODO: support chunk_seconds or padding_to (with adjusting weights if needed)
    def __init__(self, folder, sampling_rate, target_fn, augmentations=None, n_rampup_augm=0, n_repetitions=1, limit_files=0, wfunc=None, fn_target_times=None, mmap_mode="r", shared=True, label_i=0):
        self.sampling_rate = sampling_rate
        self.target_fn = target_fn
        self.augmentations = augmentations
        self.n_rampup_augm = n_rampup_augm  # number of epochs where augmentations are partially ignored (with decreasing likelihood)
        self.n_repetitions = n_repetitions if limit_files == 0 else 1  # mutually exclusive with limit_files
        self.wfunc = wfunc
        self.get_target_times = fn_target_times

        if n_repetitions == 0:
            self.audio_chunks = []
            self.labels = []
            self.weights = None
            self.label_i = 0
        else:
            self.audio_chunks = np.load(os.path.join(folder, "audio_chunks.npy"), mmap_mode=mmap_mode)
            if mmap_mode is not None:
                if hasattr(self.audio_chunks._mmap, 'madvise'):
                    self.audio_chunks._mmap.madvise(mmap.MADV_RANDOM)  # https://man7.org/linux/man-pages/man2/madvise.2.html
            n_total = len(self.audio_chunks)
            self.audio_chunks = self.audio_chunks[-limit_files:]
            if not mmap_mode and shared:
                shared_array_base = mp.RawArray(ctypes.c_float, self.audio_chunks.size)  # c_double   RawArray: not synchronized! -> use as readonly
                shared_array = np.ctypeslib.as_array(shared_array_base).reshape(self.audio_chunks.shape)
                np.copyto(shared_array, self.audio_chunks)  # shared_array[:] = self.audio_chunks
                self.audio_chunks = shared_array
            self.audio_chunks.flags.writeable = False  # make readonly
            wp_file = os.path.join(folder, "pitches_weights.npz")
            if os.path.exists(wp_file):
                pitches_velocities = load_npz(wp_file)
                self.labels, self.weights = multipitch_sparse_to_lists(pitches_velocities)
                chunk_size = len(self.labels) // n_total
                self.labels = [self.labels[i:i+chunk_size] for i in range(0, len(self.labels), chunk_size)][-limit_files:]
                self.weights = [self.weights[i:i+chunk_size] for i in range(0, len(self.weights), chunk_size)][-limit_files:]
            else:
                self.labels = np.load(os.path.join(folder, "labels.npy"))[-limit_files:]
                weights_file = os.path.join(folder, "weights.npy")
                self.weights = None
                if os.path.exists(weights_file):
                    self.weights = np.load(weights_file, mmap_mode=mmap_mode)[-limit_files:]
                    if mmap_mode is not None:
                        if hasattr(self.weights._mmap, 'madvise'):
                            self.weights._mmap.madvise(mmap.MADV_RANDOM)
            
            self.label_i = np.load(os.path.join(folder, label_i)) if isinstance(label_i, str) else label_i

        self.epoch = mp.Value('i', 0)  # see https://docs.python.org/3/library/array.html
        
    
    def __len__(self):
        return len(self.audio_chunks) * self.n_repetitions


    def __getitem__(self, idx):
        """
        returns:
          audio: audio of loaded file
          targets: label (with adjusted pitch if shift was applied)
          weights: NDarray with shape (time, 1) to weigh the target over time
        """
        idx = idx % len(self.audio_chunks)
        audio = convert_samples_to_float32(self.audio_chunks[idx])
        f0_midi = self.labels[idx]
        
        # get label weights (if needed)
        weights = None
        if self.weights:
            if self.wfunc == 'uniform':
                pass  # uniform weighting = all ones = same as no weights
            else:
                weights = self.weights[idx]
                if isinstance(weights, list) and isinstance(self.wfunc, str): 
                    if self.wfunc == 'log':
                        weights = [np.log2(w+1)/np.log2(128) for w in weights]  # wf = lambda w: np.log2(w+1)/np.log2(128)   weights is list of arrays  (= 1 audio chunk)
                    else: 
                        weights = [w/127.0 for w in weights] #  wf = lambda w: w/127.0   weights is list of arrays  (= 1 multi-pitch audio chunk)
                        if self.wfunc != 'raw':
                            print(f"WARNING: unknown weighting function: '{self.wfunc}' -- using 'raw'")
        else:
            if self.wfunc:
                weights = self.wfunc(audio, self.sampling_rate, self.get_target_times(len(audio)))

        # remove instrument labels from silent frames
        label_i = self.label_i[idx] if isinstance(self.label_i, np.ndarray) else self.label_i
        if label_i:
            if isinstance(f0_midi, list):
                label_i = [label_i if len(multipitches) > 0 else 0 for multipitches in f0_midi]  # return instrument = None where no pitch is present
            elif isinstance(f0_midi, np.ndarray):
                label_i = [label_i if f0 > 0 else 0 for f0 in f0_midi]  # return instrument = None where no pitch is present

        # augment and adjust labels
        if self.augmentations and np.random.rand() * self.n_rampup_augm <= self.epoch.value:
            audio = self.augmentations(audio, self.sampling_rate)
            t0 = self.augmentations.transforms[0]  # get parameters of pitch_shift (first in augmentation pipeline)
            pitch_shift = t0.parameters['num_semitones'] if isinstance(t0, (PitchShift, SoxPitchShift)) and t0.parameters['should_apply'] else 0.0
            if pitch_shift:
                if isinstance(f0_midi, list):
                    f0_midi = [multipitches + pitch_shift for multipitches in f0_midi]
                else:
                    if isinstance(f0_midi, np.ndarray):
                        f0_midi = f0_midi.copy()
                        f0_midi[f0_midi > 0] += pitch_shift
                    else:
                        f0_midi = f0_midi + pitch_shift
        
        # apply weights and convert to targets
        target = None
        if isinstance(f0_midi, list):  # multipitch: list of ndarrays containing all the pitches present in a timestep
            multi_outputs = []
            for tidx, multipitches in enumerate(f0_midi):
                if len(multipitches) == 0:
                    multi_outputs.append(self.target_fn(0))
                else:
                    subtargets = np.stack([self.target_fn(lbl) for lbl in multipitches])
                    if weights is not None:
                        subtargets *= np.expand_dims(weights[tidx], axis=1)
                    multi_outputs.append(subtargets.sum(axis=0))
            target = np.stack(multi_outputs)  # combine into array of targets, shape = (Time, Outputs)
        else:
            if isinstance(f0_midi, np.ndarray): # pitch for every time step -> calculate outputs for each time step
                target = np.stack([self.target_fn(label) for label in f0_midi])
            elif isinstance(f0_midi, (float, int, np.number)):  # single pitch -> calculate once and repeat (broadcast) to match time steps
                t = self.target_fn(f0_midi)
                time_dim = len(self.get_target_times(len(audio)))
                target = np.broadcast_to(t, (time_dim, t.shape[0]))
            else:
                raise ValueError(f"invalid label type: {type(f0_midi)}")
            
            if weights is not None:
                target = target * weights  # np.stack(weights) -- handle broadcasted read-only view by not using *=
        
        if label_i:
            return [audio], [target], [label_i]
        return [audio], [target]


class ArrayFileBuffer():
    def __init__(self, file, limit_rows=0, buffer_size=-1):
        self.file_handle = open(file, 'rb', buffering=buffer_size)

        # just like np.load we read the version, the header and then (in read_row()) the content
        version = np.lib.format.read_magic(self.file_handle)
        shape, fortran_order, self.dtype = np.lib.format._read_array_header(self.file_handle, version, max_header_size=256)  # default ist 10_000
        
        if fortran_order:
            raise ValueError("fortran order is not supported")
        if len(shape) != 2:
            raise ValueError("only 2D arrays are currently supported")
        
        self.rows = shape[0] if limit_rows == 0 else min(shape[0], limit_rows)
        self.cols = shape[1]
        self.bytes_per_row = self.cols * self.dtype.itemsize
        self.cur_idx_pos = 0  # index of the (next) row corresponding to the current position of the file-handle
    
    def read_row(self, idx: int):
        # self.file_handle.seek(idx * self.bytes_per_row)
        # buffer = self.file_handle.read(self.bytes_per_row)
        # return np.frombuffer(buffer, dtype=self.dtype, count=self.bytes_per_row, offset=0)
        #      np.fromfile(self.file_handle, self.dtype, count=self.shape[1])
        if idx >= self.rows:
            raise IndexError(f"Index {idx} is out of bounds for ArrayFileBuffer with {self.rows} rows")
        idx = int(idx)  # cast to int to avoid overflow errors
        offset_bytes = (idx - self.cur_idx_pos) * self.bytes_per_row   # The offset (in bytes) from the file’s current position
        self.cur_idx_pos = idx + 1  # set past current idx since the file-handle's position will be past the current indexes position after reading
        return np.fromfile(self.file_handle, self.dtype, self.cols, offset=offset_bytes)  # uses C-implementation
    
    def __len__(self):
        return self.rows


class FileBufferedDataset(torch.utils.data.Dataset):
    """ Dataset that was preprocessed and stored with the specified sampling rate in float32 format.
    Expects the files "audio_chunks.npy" and "labels.npy" to be present in the specified folder.
    Optionally, the model can load a weights file "weights.npy"
    """
    # TODO: support chunk_seconds (currently only for buffer-size hint) or padding_to (with adjusting weights if needed)
    def __init__(self, folder, sampling_rate, chunk_seconds, augmentations=None, n_rampup_augm=0, n_repetitions=1, limit_files=0, wfunc=None, fn_target_times=None):
        self.folder = folder
        self.sampling_rate = sampling_rate
        self.augmentations = augmentations
        self.n_rampup_augm = n_rampup_augm  # number of epochs where augmentations are partially ignored (with decreasing likelihood)
        self.n_repetitions = n_repetitions if limit_files == 0 else 1  # mutually exclusive with limit_files
        self.limit_files = limit_files
        self.wfunc = wfunc
        self.get_target_times = fn_target_times

        self.buffer_size = int(np.ceil(sampling_rate*chunk_seconds))
        self.audio_chunk_reader = None
        self.labels = np.load(os.path.join(folder, "labels.npy"))[-limit_files:]
        weights_file = os.path.join(folder, "weights.npy")
        self.weight_chunk_reader = ArrayFileBuffer(weights_file, limit_files, self.buffer_size) if os.path.exists(weights_file) else None

        self.epoch = mp.Value('i', 0)  # see https://docs.python.org/3/library/array.html
        
    def __len__(self):
        return len(self.labels) * self.n_repetitions

    def __getitem__(self, idx):
        """
        returns:
          audio: audio of loaded file
          targets: label (with adjusted pitch if shift was applied)
          weights: NDarray with shape (time, 1) to weigh the target over time
        """
        if self.audio_chunk_reader is None:
            self.audio_chunk_reader = ArrayFileBuffer(os.path.join(self.folder, "audio_chunks.npy"), self.limit_files, self.buffer_size)
        idx = idx % len(self.labels)
        
        audio = convert_samples_to_float32(self.audio_chunk_reader.read_row(idx))
        f0_midi = self.labels[idx]
        
        weights = []
        if self.wfunc:
            weights = self.wfunc(audio, self.sampling_rate, self.get_target_times(len(audio)))

        if self.augmentations and np.random.rand() * self.n_rampup_augm <= self.epoch.value:
            augmented = self.augmentations(audio, self.sampling_rate)
            t0 = self.augmentations.transforms[0]  # get parameters of pitch_shift (first in augmentation pipeline)
            pitch_shift = t0.parameters['num_semitones'] if isinstance(t0, (PitchShift, SoxPitchShift)) and t0.parameters['should_apply'] else 0.0
            return [augmented], [f0_midi + pitch_shift], [weights]

        return [audio], [f0_midi], [weights]
