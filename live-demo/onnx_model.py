import numpy as np
import onnxruntime as ort
from resampy import resample
from train.model_utils import argrelmax_custom

def _preproc_inputs(audio, sr, target_sr, input_size, center=False, hide_notifications_dict=None):
    # input format [B, S, [C]] = batch, sample, [channel]
    # preproc resample and make mono if needed
    if len(audio.shape) >= 2 and audio.shape[-1] <= 2:  # if the last dimension has size 1 or 2, we assume it to be channels
        audio = audio.mean(-1)  # convert stereo to mono
        if 2 not in hide_notifications_dict:
            print("mono: ", audio.shape, audio.dtype, audio.min(), audio.max())
            hide_notifications_dict[2] = True

    if sr != target_sr:
        audio = resample(audio, sr, target_sr)  # default axis = -1
        if sr not in hide_notifications_dict:
            print(f"NOTE: resampling from {sr} to {target_sr}")
            hide_notifications_dict[sr] = True
    
    if center:
        audio = np.pad(audio, input_size // 2)

    inputs = _manual_input_normalization(audio)
    return inputs

def _manual_input_normalization(audio):
    if len(audio.shape) != 2:
        raise ValueError(f"Wrong dimensionality of {len(audio.shape)} for audio input. Expected 2")

    # vectorized version of [(x - x.mean()) / np.sqrt(x.var() + 1e-7) for x in audio]
    return (audio - audio.mean(axis=1)[:, np.newaxis]) / np.sqrt(audio.var(axis=1)[:, np.newaxis] + 1e-7)

class OnnxModel():
    """ data2vec-music finetuned model for real-time inference """

    def __init__(self, onnx_path, voiced_frame_threshold=0.6, multipitch_peak_threshold=0.4, cpu=False):
        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold

        self.sampling_rate = 16_000
        self.input_size = 400  # in samples (=25ms)
        self.hop_size = 320  # in samples (=20ms)
        self.prediction_local_avg_neighborhood = 4
        self.n_outputs_per_semitone = 5
        self.label_range = [9,120]
        self.output_dim = (self.label_range[1] - self.label_range[0] + 1) * self.n_outputs_per_semitone
        self.output_midi_values = self.output_to_midi(np.arange(self.output_dim))
        
        """
        NvTensorRTRTXExecutionProvider NVIDIA RTX-enabled TensorRT
        TensorrtExecutionProvider NVIDIA TensorRT - optimized for inference, includes graph optimizations [operator fusion, kernel selection etc.] -- can take a while on first run to initialize
        CUDAExecutionProvider NVIDIA - more general GPU acceleration - typically for training purposes
        CPUExecutionProvider CPU execution - fallback.

        XnnpackExecutionProvider (cross-platform)
        NnapiExecutionProvider (Android)
        CoreMLExecutionProvider (iOS)
        OpenVINOExecutionProvider - intel optimization framework for CPU/GPU/NPU
        DnnlExecutionProvider (Intel CPU)
        DmlExecutionProvider (DirectML - now WinML)

        Others: MIGraphXExecutionProvider, VitisAIExecutionProvider, QNNExecutionProvider, VSINPUExecutionProvider, JsExecutionProvider, ArmNNExecutionProvider, ACLExecutionProvider, RknpuExecutionProvider, WebNNExecutionProvider, WebGpuExecutionProvider, CANNExecutionProvider, AzureExecutionProvider
        """
        # self.session = ort.InferenceSession(onnx_path, providers=['TensorrtExecutionProvider'])
        self.session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider'])  # onnxruntime.get_available_providers()  onnxruntime.get_all_providers()
        self.input_name = self.session.get_inputs()[0].name  # normally corresponds to "input" for our models

        # rolling input cache
        self.input_cache = np.zeros((1, self.input_size), dtype=np.float32)  # torch.zeros((1, self.model.input_size), dtype=torch.float32).to(self.model.device)
        self.long_input_cache = np.zeros((1, self.input_size + 12*self.hop_size), dtype=np.float32)

        # 2-stage inference for real-time optimizations to avoid re-executing the same feature extraction every time
        # channels = self.model.model.feature_extractor.conv_layers[0].out_conv_dim
        # self.feature_cache = np.zeros((1, 13, channels), dtype=np.float32)  # torch.zeros((1, 13, channels), dtype=torch.float32).to(self.model.device)
        
    def output_to_midi(self, out_idx):
        return ((out_idx - self.n_outputs_per_semitone // 2) / self.n_outputs_per_semitone) + self.label_range[0]
    
    # predict current chunk, using missing input from cache
    def predict_audio_chunk(self, audio_chunk, sr):
        # process the next hop_size samples
        if len(audio_chunk) != self.hop_size:
            raise ValueError("incorrect input size: " + len(audio_chunk))
        
        # NOTE: audio_chunk needs to be shape (1,N)
        audio = _preproc_inputs(audio_chunk[np.newaxis, :], sr, self.sampling_rate, self.input_size, False)

        # update input cache (keeps remaining inputs to fill a full input)
        self.input_cache = np.roll(self.input_cache, shift=-self.hop_size, axis=1)
        self.input_cache[0, -self.hop_size:] = audio
        inputs = {self.input_name: self.input_cache}  # audio.astype(np.float32)

        # real-time optimization: use 2-stage inference with feature extraction
        # extract_features = model.feature_extractor(self.input_cache)  # .transpose(1, 2)  # (B, C, T) -> (B, T, C)
        # self.feature_cache = torch.roll(self.feature_cache, shifts=-1, dims=1)
        # self.feature_cache[0, -1] = extract_features[0, :, -1]
        
        # hidden_states, norm_extract_features = model.feature_projection(self.feature_cache)  # (B, T, C)

        # position_embeddings = model.encoder.pos_conv_embed(hidden_states)
        # last_state = hidden_states[:, -1:] + position_embeddings[:, -1:]
        # last_state = model.encoder.layer_norm(last_state)
        
        # outputs = model.downstream(last_state)
        # activations = torch.sigmoid(outputs).numpy(force=True).squeeze()
        
        out = self.session.run(None, inputs)[0]
        return out
    
    # predict current chunk with longer audio sequence
    def predict_audio(self, audio_chunk, sr):
        if len(audio_chunk) != self.hop_size:
            raise ValueError("incorrect input size: " + len(audio_chunk))
        
        self.long_input_cache = np.roll(self.long_input_cache, shift=-self.hop_size, axis=1)
        self.long_input_cache[0, -self.model.hop_size:] = audio_chunk
        audio = _preproc_inputs(self.long_input_cache, sr, self.sampling_rate, self.input_size, False)
        inputs = {self.input_name: audio.astype(np.float32)}
        
        out = self.session.run(None, inputs)[0]
        return out
    

    def to_local_average_midi_multipitch(self, activation, peak_threshold=0.1) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        find peaks and calculate the weighted average cents within `prediction_local_avg_neighborhood` outputs

        activations: raw activations ([Batch,Time], OutputClasses)
        returns: list of list of pitches and list of list of corresponding confidences
        """

        pitches_list = []
        confidences_list = []
        for act in activation.reshape((-1, activation.shape[-1])):
            pitches = np.array([])
            confidences = np.array([])
            peak_indices = argrelmax_custom(act, peak_threshold, order=2)
            lavgs = self._local_average(act, peak_indices)
            mask = lavgs > 0
            pitches = np.concatenate((pitches, lavgs[mask]))
            confidences = np.concatenate((confidences, act[peak_indices[mask]]))
            pitches_list.append(pitches)
            confidences_list.append(confidences)
        return pitches_list, confidences_list
    
    def _local_average(self, activation, center_indices):
        """
        activations: raw activations ([n], OutputClasses)
        center_indices: scalar or array of scalars
        """
        starts = np.maximum(0, center_indices - self.prediction_local_avg_neighborhood)  # fmax
        ends = np.minimum(activation.shape[-1], center_indices + self.prediction_local_avg_neighborhood + 1)  # fmin
        
        r = np.arange(activation.shape[-1])  # Range array for the length of outputs
        mask = (r >= np.expand_dims(starts, -1)) & (r < np.expand_dims(ends, -1))  # Broadcasting magic to give us the mask of places
        masked_activations = activation * mask
        numerator = np.sum(masked_activations * self.output_midi_values, axis=-1)
        denominator = np.sum(masked_activations, axis=-1)
        return np.where(denominator != 0, numerator / denominator, 0)
