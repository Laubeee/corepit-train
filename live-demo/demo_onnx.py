import numpy as np
import pyaudio
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import threading
import time

from .onnx_model import OnnxModel


### TODO ###
# - use long-term mean and variance by storing the number of processed samples


# --- Configuration ---
CHUNK_SIZE = 320
FORMAT = pyaudio.paFloat32
CHANNELS = 1
RATE = 16000
SECONDS_TO_DISPLAY = 5  # Length of the visualization window in seconds
HISTORY_CHUNKS = int(RATE / CHUNK_SIZE * SECONDS_TO_DISPLAY)
PITCH_THRESHOLD = 0.55
MULTIPITCH_THRESHOLD = 0.66 # 0.35
MULTIPITCH_THRESHOLD_LOW = 0.3
CPU = False

MODEL = "C:/projects/music_transcription/models/d2v/m6.9/d2v_v3_211_88e_9-120.onnx"

pitch_estimator = OnnxModel(MODEL, PITCH_THRESHOLD, MULTIPITCH_THRESHOLD, cpu=CPU)

# --- Audio Stream Thread ---
# We use a separate thread to handle audio I/O so the visualization doesn't freeze.
class AudioStreamThread(threading.Thread):
    def __init__(self, audio_data_queue):
        super().__init__()
        self.audio_data_queue = audio_data_queue
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.running = True

    def run(self):
        def callback(in_data, frame_count, time_info, status):
            # Put the new audio chunk into the queue
            self.audio_data_queue.append(np.frombuffer(in_data, dtype=np.float32))
            return (in_data, pyaudio.paContinue)

        self.stream = self.p.open(format=FORMAT,
                                  channels=CHANNELS,
                                  rate=RATE,
                                  input=True,
                                  frames_per_buffer=CHUNK_SIZE,
                                  stream_callback=callback)

        print("Audio stream started. Press Ctrl+C to stop.")
        self.stream.start_stream()
        while self.running:
            time.sleep(0.2)  # Keep the thread alive -- controls the max delay to terminate after ending the script
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

    def stop(self):
        self.running = False


# --- Main Visualization Logic ---
if __name__ == "__main__":
    # Initialize plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Real-Time Pitch Visualization", fontsize=16)
    
    # Left subplot: Activation Map
    ax1.set_title("Activation Map")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("MIDI Pitch")
    ax1.set_yticks(np.arange((12-9)*5, 560, 12*5))  # midi 12 = C0
    ax1.set_yticklabels([f'C{i}' for i in range(0, 10)])
    ax1.set_ylim(-0.5, 559.5)
    ax1.grid(True, which='both', axis='y', linestyle='--', linewidth=0.5, color='gray')
    ax1.set_aspect('auto')
    
    # Initialize the heatmap image with a black background
    heatmap_data = np.zeros((560, HISTORY_CHUNKS))
    im1 = ax1.imshow(heatmap_data, cmap='viridis', aspect='auto', origin='lower',
                     extent=[0, SECONDS_TO_DISPLAY, -0.5, 559.5], vmin=0, vmax=1)
    
    # Right subplot: Piano Roll
    ax2.set_title("Piano Roll")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("MIDI Pitch")
    ax2.set_yticks(np.arange(12-9, 112, 12))  # midi 12 = C0
    ax2.set_yticklabels([f'C{i}' for i in range(0, 10)])
    ax2.set_ylim(-0.5, 111.5)
    ax2.grid(True, which='both', axis='y', linestyle='--', linewidth=0.5, color='gray')
    ax2.set_aspect('auto')

    # Initialize thresholded image
    roll_data = np.ones((112, HISTORY_CHUNKS))
    # roll_data_low = np.ones((112, HISTORY_CHUNKS))
    im2 = ax2.imshow(roll_data, cmap='gray', aspect='auto', origin='lower',
                     extent=[0, SECONDS_TO_DISPLAY, -0.5, 111.5], vmin=0, vmax=1)

    # Queue to hold incoming audio data from the thread
    audio_data_queue = deque()
    
    # Start the audio capture thread
    audio_thread = AudioStreamThread(audio_data_queue)
    audio_thread.start()

    def update_plot(frame):
        """
        This function is called by FuncAnimation to update the plot.
        """
        # Process all new chunks since the last frame
        global heatmap_data
        global roll_data
        # global roll_data_low

        new_data_processed = False
        while audio_data_queue:
            audio_chunk = audio_data_queue.popleft()
            
            activations = pitch_estimator.predict_audio_chunk(audio_chunk, RATE)  # predict only 400ms at a time
            # activations = pitch_estimator.predict_audio(audio_chunk, RATE)

            # predict_frames:
            # pitches = self.to_local_average_midi(activations)
            # confidences = activations.max(axis=-1)

            pitches, conf = pitch_estimator.to_local_average_midi_multipitch(activations, peak_threshold=MULTIPITCH_THRESHOLD) 
            pitches = pitches[-1]
            # pitches_low, conf = pitch_estimator.to_local_average_midi_multipitch(activations, peak_threshold=MULTIPITCH_THRESHOLD_LOW) 
            # pitches_low = pitches_low[-1]
            
            # update heatmap
            heatmap_data = np.roll(heatmap_data, shift=1, axis=1)
            heatmap_data[:, 0] = np.array(activations) # copy array # .reshape(-1, 1)[:, 0]
            
            # For piano roll, get pitches above a certain threshold
            # pitches = np.where(activations > MULTIPITCH_THRESHOLD)
            roll_data = np.roll(roll_data, shift=1, axis=1)
            roll_data[:, 0] = np.ones(roll_data.shape[0])
            roll_data[:, 0][pitches.round().astype(np.int32) - 9] = 0  # subtract offset

            # roll_data_low = np.roll(roll_data_low, shift=1, axis=1)
            # roll_data_low[:, 0] = np.ones(roll_data_low.shape[0])
            # roll_data_low[:, 0][pitches_low.round().astype(np.int32) - 9] = 0.75  # subtract offset
            
            new_data_processed = True
            
        if not new_data_processed:
            return im1, im2  # No new data, nothing to update
        
        # --- Update images ---
        im1.set_array(heatmap_data)
        im2.set_array(roll_data)
        # im2.set_array(roll_data * roll_data_low)
        return im1, im2

    # Create the animation
    ani = animation.FuncAnimation(fig, update_plot, interval=20, blit=False, save_count=HISTORY_CHUNKS)
    
    try:
        plt.show()
    except KeyboardInterrupt:
        print("Stopping visualization...")
    finally:
        audio_thread.stop()
        audio_thread.join()
