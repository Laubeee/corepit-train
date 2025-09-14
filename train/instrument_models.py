import os
import numpy as np
import torch
from torch.optim.optimizer import Optimizer
from transformers import Wav2Vec2Processor, Data2VecAudioModel, Wav2Vec2FeatureExtractor, AutoModel

from .model_utils import get_target_times, crop_and_concatenate_d2v_model, d2v_set_requires_grad, d2v_preproc_audio, init_MLP

class InstrumentModel(torch.nn.Module):
    def __init__(self, n_classes, device, input_size, hop_size) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.device = device
        self.input_size = input_size
        self.hop_size = hop_size
        self.sampling_rate = 0  # inheriting models need to set this properly!
    
    def get_target_times(self, n_samples):
        """ convenience method """
        return get_target_times(n_samples, self.input_size, self.hop_size, self.sampling_rate)


class MERT_Base_I(InstrumentModel):
    INPUT_SIZE = 400
    HOP_SIZE = 320

    def __init__(self, processor, model, n_classes=12, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 train_encoder=False, train_FE=False, concat_feature_extractor=False):
        super().__init__(n_classes, device, self.INPUT_SIZE, self.HOP_SIZE)
        self.processor = processor
        self.model = model
        self.n_hidden_units = n_hidden_units
        self.n_pos_conv_embed_layers = len(self.model.encoder.pos_conv_embed.layers) if n_layers[0] < 0 else n_layers[0]
        self.n_attention_layers = len(self.model.encoder.layers) if n_layers[1] < 0 else n_layers[1]
        self.train_encoder = train_encoder
        self.train_FE = train_FE
        self.concat_feature_extractor = concat_feature_extractor

        input_dim = crop_and_concatenate_d2v_model(self.model, self.n_pos_conv_embed_layers, self.n_attention_layers, 
                                                   self.train_encoder, self.concat_feature_extractor)  # crop and concatenate layers
        d2v_set_requires_grad(self.model, self.train_FE, self.train_encoder)
        self.model.to(device)
        
        self.downstream = init_MLP(input_dim, n_classes, self.n_hidden_units)
        self.downstream.to(device)

        self.hide_notifications_dict = {}
    
    def train(self):
        self.downstream.train()
        if self.train_encoder:
            if self.train_FE:
                self.model.feature_extractor.train()
                self.model.feature_projection.train()
            self.model.encoder.train()
    
    def eval(self):
        self.downstream.eval()
        if self.train_encoder:
            if self.train_FE:
                self.model.feature_extractor.eval()
                self.model.feature_projection.eval()
            self.model.encoder.eval()
    
    def get_init_args(self):
        attrs = ["n_classes", "n_hidden_units", "device", "n_pos_conv_embed_layers", "n_attention_layers", 
                 "train_encoder", "train_FE", "concat_feature_extractor"]
        return {attr:getattr(self, attr) for attr in attrs}
    
    def get_embedding(self, audio, sr):
        audio = d2v_preproc_audio(audio, sr, self.sampling_rate, self.hide_notifications_dict)
        inputs = self.processor(audio.astype(np.float64), sampling_rate=sr, return_tensors="pt")
        inputs.to(self.device)
        with torch.set_grad_enabled(self.train_encoder):  # False will cause NO gradients to be computed, also during forward-pass.
            outputs = self.model(**inputs, output_hidden_states=False)  # last_hidden_state, extract_features, hidden_states
        
        return outputs['last_hidden_state']

    def forward(self, audio, sr):
        return self.downstream(self.get_embedding(audio, sr))

    def predict(self, audio, sr):
        """ forward without gradient computation
        returns estimated softmax activations of instrument classes
        """
        with torch.no_grad():
            outputs = self.forward(audio, sr)
            # predictions = outputs.mean(axis=-2).argmax(axis=-1)).numpy(force=True)
            return torch.softmax(outputs).numpy(force=True)


class Data2VecFineTuningI(MERT_Base_I):
    def __init__(self, n_classes=12, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 train_encoder=False, train_FE=False, concat_feature_extractor=False):
        processor = Wav2Vec2Processor.from_pretrained("facebook/data2vec-audio-base-960h")
        model = Data2VecAudioModel.from_pretrained("m-a-p/music2vec-v1")
        super().__init__(processor, model, n_classes, n_hidden_units, device, 
                         n_layers, train_encoder, train_FE, concat_feature_extractor)
        self.sampling_rate = processor.feature_extractor.sampling_rate


class MERTv0pFineTuningI(MERT_Base_I):
    def __init__(self, n_classes=12, n_hidden_units=[512], device="cpu", n_layers=(-1, 0), 
                 train_encoder=False, train_FE=False, concat_feature_extractor=False):
        processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v0-public", trust_remote_code=True)
        model = AutoModel.from_pretrained("m-a-p/MERT-v0-public", trust_remote_code=True)
        super().__init__(processor, model, n_classes, n_hidden_units, device, 
                         n_layers, train_encoder, train_FE, concat_feature_extractor)
        self.sampling_rate = processor.sampling_rate


class ModelTrainerI():
    model: InstrumentModel
    optimizer: Optimizer
    logs: dict

    """ wrapper object to store optimizer and metric history """
    def __init__(self, model: InstrumentModel, optimizer: Optimizer, logs: dict = {}):
        self.model = model
        self.optimizer = optimizer
        self.logs = logs  # dict where key = metric and value = list of values per epoch
    
    def save(self, filename):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        torch.save(self, filename)
    
    def save_state(self, filename):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        if not filename.endswith(".tar"):
            filename += ".tar"
            
        additional_states = {}
        if self.model.train_FE:
            additional_states['backbone_state'] = self.model.model.state_dict()
        elif self.model.train_encoder:
            additional_states['backbone_encoder_state'] = self.model.model.encoder.state_dict()
        torch.save(additional_states | {
            'model_type': type(self.model),  # such that we can instantiate it?
            'init_args': self.model.get_init_args(),  # arguments to be passed to constructor
            'downstream_state': self.model.downstream.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'logs': self.logs,
        }, filename)

    @staticmethod
    def load(filename):
        if filename.endswith(".tar"):
            return ModelTrainerI.load_state(filename)
        return torch.load(filename)
    
    @staticmethod
    def load_state(filename):
        d = torch.load(filename)

        # handle disentangled layer arguments
        if "n_attention_layers" in d['init_args']:
            if "n_pos_conv_embed_layers" in d['init_args']:
                d['init_args']['n_layers'] = (d['init_args']['n_pos_conv_embed_layers'], d['init_args']['n_attention_layers'])
                del d['init_args']['n_pos_conv_embed_layers']
            else:
                d['init_args']['n_layers'] = (-1, d['init_args']['n_attention_layers'])
            del d['init_args']['n_attention_layers']
        
        # initialize instance of type model_type and load state
        if d['model_type'] not in [Data2VecFineTuningI, MERTv0pFineTuningI]:
            raise ValueError(f"Model Type {d['model_type']} is not supported")
        model = d['model_type'](**d['init_args'])
        model.downstream.load_state_dict(d['downstream_state'])
        if 'backbone_state' in d:
            model.model.load_state_dict(d['backbone_state'])
        elif 'backbone_encoder_state' in d:
            model.model.encoder.load_state_dict(d['backbone_encoder_state'])
        
        # restore optimizer
        opt = torch.optim.Adam(model.downstream.parameters())
        if model.train_encoder:
            opt.add_param_group({'params': model.model.encoder.parameters()})
        if model.train_FE:
            opt.add_param_group({'params': list(model.model.feature_extractor.parameters()) + list(model.model.feature_projection.parameters())})
        opt.load_state_dict(d['optimizer_state'])  # state includes lr
        # Remember to call model.eval() / model.train() to set dropout and batch normalization layers' mode before running inference. Failing to do this will yield inconsistent inference results
        return ModelTrainerI(model, opt, d['logs'])
    
    def log(self, metric: str, epoch: int, value: float):
        if metric not in self.logs:
            self.logs[metric] = [None]*(epoch + 1)
            self.logs[metric][epoch] = value
        else:
            self.logs[metric] += [None]*(epoch + 1 - len(self.logs[metric]))
            self.logs[metric][epoch] = value
