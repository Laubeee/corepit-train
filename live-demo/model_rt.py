import warnings
import numpy as np
import torch


from train.pitch_models import ModelTrainer, SimplifiedD2vModel, Data2VecFineTuning, MERTv0pFineTuning, CustomData2Vec, PlainD2vModel, _preproc_inputs

class D2vRtModel():
    """ data2vec-music finetuned model for real-time inference """

    def __init__(self, model_path, voiced_frame_threshold=0.6, multipitch_peak_threshold=0.4, cpu=False):
        self.voiced_frame_threshold = voiced_frame_threshold
        self.multipitch_peak_threshold = multipitch_peak_threshold
        
        self.model = ModelTrainer.load_model(model_path, cpu=cpu)
        if hasattr(self.model, 'sampling_rate'):
            self.sampling_rate = self.model.sampling_rate
        else:
            self.sampling_rate = 16_000
            warnings.warn("No model sampling rate found, using default 16kHz", UserWarning)

        # 
        if isinstance(self.model, (Data2VecFineTuning, MERTv0pFineTuning)):
            SimplifiedD2vModel.convertD2v(self.model)
        elif not isinstance(self.model, (SimplifiedD2vModel, CustomData2Vec)):
            raise ValueError("Unexpected model type: " + self.model)
        self.model.eval()  # set to eval mode

        channels = self.model.model.feature_extractor.conv_layers[0].out_conv_dim
        self.input_cache = torch.zeros((1, self.model.input_size), dtype=torch.float32).to(self.model.device)
        self.feature_cache = torch.zeros((1, 13, channels), dtype=torch.float32).to(self.model.device)

        self.long_input_cache = np.zeros(self.model.input_size + 12*self.model.hop_size, dtype=np.float32)
        
    
    def predict_audio_chunk(self, audio_chunk, sr):
        if len(audio_chunk) != self.model.hop_size:
            raise ValueError("incorrect input size: " + len(audio_chunk))
        with torch.no_grad():
            model: PlainD2vModel = self.model.model
            inp = _preproc_inputs(self.model.processor, audio_chunk, sr, self.sampling_rate, self.model.input_size, False, {})['input_values'].to(self.model.device)
            self.input_cache = torch.roll(self.input_cache, shifts=-self.model.hop_size, dims=1)
            self.input_cache[0, -self.model.hop_size:] = inp

            extract_features = model.feature_extractor(self.input_cache)
            # extract_features = extract_features.transpose(1, 2)  # (B, C, T) -> (B, T, C)
            self.feature_cache = torch.roll(self.feature_cache, shifts=-1, dims=1)
            self.feature_cache[0, -1] = extract_features[0, :, -1]
            
            hidden_states, norm_extract_features = model.feature_projection(self.feature_cache)  # (B, T, C)

            position_embeddings = model.encoder.pos_conv_embed(hidden_states)
            # hidden_states = hidden_states + position_embeddings
            last_state = hidden_states[:, -1:] + position_embeddings[:, -1:]
            last_state = model.encoder.layer_norm(last_state)
            
            outputs = model.downstream(last_state)
            activations = torch.sigmoid(outputs).numpy(force=True).squeeze()

            return activations
    

    def predict_audio(self, audio_chunk, sr):
        if len(audio_chunk) != self.model.hop_size:
            raise ValueError("incorrect input size: " + len(audio_chunk))
        with torch.no_grad():
            model: PlainD2vModel = self.model.model
            self.long_input_cache = np.roll(self.long_input_cache, shift=-self.model.hop_size)
            self.long_input_cache[-self.model.hop_size:] = audio_chunk
            inp = _preproc_inputs(self.model.processor, self.long_input_cache, sr, self.sampling_rate, self.model.input_size, False, {})

            extract_features = model.feature_extractor(inp['input_values'].to(self.model.device))
            extract_features = extract_features.transpose(1, 2)  # (B, C, T) -> (B, T, C)
            hidden_states, norm_extract_features = model.feature_projection(extract_features)  # (B, T, C)

            position_embeddings = model.encoder.pos_conv_embed(hidden_states)
            hidden_states = hidden_states + position_embeddings
            last_state = hidden_states[:, -1:] + position_embeddings[:, -1:]
            last_state = model.encoder.layer_norm(last_state)
            
            outputs = model.downstream(last_state)
            activations = torch.sigmoid(outputs).numpy(force=True).squeeze()

            return activations
