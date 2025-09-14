import numpy as np
import torch
from resampy import resample  # import torchaudio.transforms as T

from transformers.modeling_outputs import BaseModelOutput
from transformers.models.data2vec.modeling_data2vec_audio import Data2VecAudioEncoder

def get_peaks(outputs, thresh):
    """ get peak of output array """
    # TODO: check if we can analytically decide threshold (look at percentile-drop curve or similar)
    from warnings import warn
    warn("The 'OldClsName' class was renamed [...]", DeprecationWarning)
    indices = np.nonzero(outputs > thresh)[0]  # np.where(outputs > 0.1)[0]
    m, prev = -1, -1
    peak_indices = []
    for i in indices:
        if prev >= 0 and i - prev > 1:
            peak_indices.append(m)
            m = i
        elif outputs[i] > outputs[m] or m < 0:
            m = i
        prev = i
    if m >= 0:
        peak_indices.append(m)
    return peak_indices  # , [outputs[i] for i in peak_indices]


def get_target_times(n_samples, input_size, hop_size, sampling_rate):
        # NOTE: this assumes sample 0 corresponds to the starting point
        half_input = input_size // 2
        #      np.arange(200,        n_samples - 200 + 1,        320     ) / sampling_rate
        return np.arange(half_input, n_samples - half_input + 1, hop_size) / sampling_rate


def argrelmax_custom(data: np.ndarray, min_threshold: float, order=1):
    # adapted from scipy argrelmax
    results = data > min_threshold
    locs = np.arange(0, data.shape[0])[results]
    main = data.take(locs, axis=0, mode='clip')
    for shift in range(1, order + 1):
        if ~results.any():
            return np.nonzero(results)[0]
        plus = data.take(locs + shift, axis=0, mode='clip')
        minus = data.take(locs - shift, axis=0, mode='clip')
        results[locs] &= (main >= plus) & (main >= minus)  # greater-than to include border values (and potential "flat" peak with 2 peak values next to each other)
    return np.nonzero(results)[0]


class NoOp(torch.nn.Module):
    def __init__(self, outputGenerator=None, *args: any, **kwargs: any) -> None:
        super().__init__()
        self.outputGenerator = outputGenerator

    def forward(self, input: torch.Tensor, *args: any, **kwargs: any) -> torch.Tensor:
        if self.outputGenerator:
            return self.outputGenerator(input, *args, **kwargs)
        else:
            return input


class Data2VecAudioConcatEncoder(torch.nn.Module):
    """ An alternative encoder to Data2VecAudioEncoder that simply concatenates the output from the feature extractor 
    with the positional convolutions """
    
    def __init__(self, encoder: Data2VecAudioEncoder):  #  encoder.pos_conv_embed, encoder.layer_norm.eps
        super().__init__()
        self.pos_conv_embed = encoder.pos_conv_embed
        self.output_dim = self.pos_conv_embed.layers[0].conv.in_channels + self.pos_conv_embed.layers[-1].conv.out_channels
        self.layer_norm = torch.nn.LayerNorm(self.output_dim, eps=encoder.layer_norm.eps)
        self.dropout = encoder.dropout

    def forward(self, x: torch.tensor, **kwargs):
        position_embeddings = self.pos_conv_embed(x)
        x = torch.cat((x, position_embeddings), dim=-1)
        x = self.layer_norm(x)
        x = self.dropout(x)
        return BaseModelOutput(last_hidden_state=x, hidden_states=None, attentions=None)


class Data2VecAudioConcatEncoderWithAttention(torch.nn.Module):
    """ An alternative encoder to Data2VecAudioEncoder that simply concatenates the output from the feature extractor 
    with the positional convolutions """
    
    def __init__(self, encoder: Data2VecAudioEncoder):  #  encoder.pos_conv_embed, encoder.layer_norm.eps
        super().__init__()
        self.encoder = encoder
        self.output_dim = encoder.pos_conv_embed.layers[0].conv.in_channels + encoder.layer_norm.normalized_shape[0]

    def forward(self, x: torch.tensor, **kwargs):
        hidden_states = self.encoder(x, **kwargs)
        x = torch.cat((x, hidden_states['last_hidden_state']), dim=-1)
        return BaseModelOutput(last_hidden_state=x, hidden_states=None, attentions=None)


def crop_and_concatenate_d2v_model(model, n_pos_conv_embed_layers, n_attention_layers, train_encoder, concat_feature_extractor):
    if n_pos_conv_embed_layers == 0 and n_attention_layers == 0:
        model.encoder = NoOp(lambda input, **kwargs: BaseModelOutput(last_hidden_state=input, hidden_states=None, attentions=None))
        input_dim = model.feature_projection.projection.out_features
    else:
        if n_pos_conv_embed_layers < len(model.encoder.pos_conv_embed.layers):
            if train_encoder:
                model.encoder.layer_norm.reset_parameters()  # reset layer norm for re-training
            else:
                model.encoder.layer_norm = torch.nn.Identity()  # replace trained layer norm with NoOp
        
        model.encoder.pos_conv_embed.layers = model.encoder.pos_conv_embed.layers[0:n_pos_conv_embed_layers]
        model.encoder.layers = model.encoder.layers[0:n_attention_layers]

        if concat_feature_extractor:
            model.encoder = Data2VecAudioConcatEncoder(model.encoder) if n_attention_layers == 0 else \
                Data2VecAudioConcatEncoderWithAttention(model.encoder)
            input_dim = model.encoder.output_dim
        else:
            input_dim = model.encoder.layer_norm.normalized_shape[0]
    return input_dim

def d2v_set_requires_grad(model, train_FE, train_encoder):
    for p in model.parameters():  # freeze model
        p.requires_grad = False
    if train_FE:
        for p in model.parameters():  # un-freeze all layers
            p.requires_grad = True
    elif train_encoder:
        for p in model.encoder.parameters():  # un-freeze encoder
            p.requires_grad = True


def d2v_preproc_audio(audio, audio_sr, sampling_rate, hide_notifications_dict):
    # preproc resample and make mono if needed - input format: [B, S, [C]] = batch, sample, [channel]
    if len(audio.shape) >= 2 and audio.shape[-1] <= 2:  # if the last dimension has size 1 or 2, we assume it to be channels
        audio = audio.mean(-1)  # convert stereo to mono
        if 2 not in hide_notifications_dict:
            print("mono: ", audio.shape, audio.dtype, audio.min(), audio.max())
            hide_notifications_dict[2] = True

    if audio_sr != sampling_rate:
        audio = resample(audio, audio_sr, sampling_rate)  # default axis = -1
        if audio_sr not in hide_notifications_dict:
            print(f"NOTE: resampling from {audio_sr} to {sampling_rate}")
            hide_notifications_dict[audio_sr] = True
        audio_sr = sampling_rate
    return audio


def init_MLP(input_dim, output_dim, n_hidden_units):
    downstream = torch.nn.Sequential()
    for i, hidden_units in enumerate(n_hidden_units):
        hu, drop = hidden_units if isinstance(hidden_units, tuple) else (hidden_units, 0.0)
        downstream.add_module(f"linear_{i+1}", torch.nn.Linear(input_dim, hu))
        if drop > 0.0:
            downstream.add_module(f"drop_{i+1}", torch.nn.Dropout(drop))
        downstream.add_module(f"GELU_{i+1}", torch.nn.GELU())
        input_dim = hu
    downstream.add_module(f"linear_{len(n_hidden_units)+1}", torch.nn.Linear(input_dim, output_dim))
    # add sigmoid for inference: self.downstream.add_module("output", torch.nn.Sigmoid())  # Softmax for simple single-label classification
    return downstream
