import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io.wavfile as wav
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

#loading the WavVec2 model
processor= Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model= Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

def load_dataset(folder):
    files=[]
    for root, _, filenames in os.walk(folder):
        for file in filenames:
            if file.endswith(".wav"):
                files.append(os.path.join(root, file))
    return sorted(files)

#manual labels as from our voiced_unvoiced.py file
#this will act as ground truth
def simple_voiced_unvoiced(signal, sr, frame_size=0.025, stride=0.01):
    frame_len=int(frame_size*sr)
    step= int(stride*sr)
    labels= []
    for i in range(0,len(signal)-frame_len,step):
        frame= signal[i:i+frame_len]
        energy= np.sum(frame**2)
        zcr= np.sum(np.abs(np.diff(np.sign(frame))))/len(frame)
        if energy>0.01 and zcr<0.2:
            labels.append(1)
        else:
            labels.append(0)
    return np.array(labels)

#labelling these with the model
def model_voiced_unvoiced(audio_path):
    sr,speech= wav.read(audio_path)
    speech= speech.astype(float)
    speech= speech/np.max(np.abs(speech))
    inputs= processor(speech,sampling_rate=sr,return_tensors="pt",
                      padding=True)
    with torch.no_grad():
        logits= model(inputs.input_values).logits
    probabilites= torch.softmax(logits,dim=-1)
    confidence= torch.max(probabilites, dim=-1).values.squeeze().numpy()
    confidence= confidence/np.max(confidence)
    labels= (confidence>0.5).astype(int)
    return labels

def align_lengths(a,b):
    min_len= min(len(a),len(b))
    return a[:min_len],b[:min_len]

#root mean squre error
def compute_rmse(a,b):
    return np.sqrt(np.mean((a-b)**2))

def compute_dataset_rmse(files):
    rmses= []
    for file_path in files:
        sr,speech= wav.read(file_path)
        speech= speech.astype(float)
        if np.max(np.abs(speech))!= 0:
            speech= speech/np.max(np.abs(speech))
        manual= simple_voiced_unvoiced(speech,sr)
        model_labels= model_voiced_unvoiced(file_path)
        manual,model_labels= align_lengths(manual,model_labels)
        rmse= compute_rmse(manual,model_labels)
        rmses.append(rmse)
    print("\n******DATASET RESULTS******")
    print(f"Files processed: {len(rmses)}")
    print(f"Average RMSE: {np.mean(rmses):.4f}")
    print(f"Min RMSE: {np.min(rmses):.4f}")
    print(f"Max RMSE: {np.max(rmses):.4f}")

#just a navigator for a better visualization of whole dataset
class PhonemeNavigator:
    def __init__(self,files):
        self.files= files
        self.index= 0
        self.fig, self.ax= plt.subplots()
        self.fig.canvas.mpl_connect('key_press_event',self.on_key)
        self.update_plot()
        plt.show()

    def update_plot(self):
        self.ax.clear()
        file_path= self.files[self.index]
        sr, speech= wav.read(file_path)
        speech= speech.astype(float)
        speech= speech/np.max(np.abs(speech))
        manual= simple_voiced_unvoiced(speech,sr)
        model_labels= model_voiced_unvoiced(file_path)
        manual,model_labels= align_lengths(manual,model_labels)
        rmse= compute_rmse(manual,model_labels)
        self.ax.plot(manual,label="Manual")
        self.ax.plot(model_labels,label="Model",alpha=0.7)
        self.ax.set_title(f"{os.path.basename(file_path)} | RMSE: {rmse:.3f}")
        self.ax.set_xlabel("Frame Index")
        self.ax.set_ylabel("Voiced(1)/Unvoiced(0)")
        self.ax.legend()
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key== 'right':
            self.index= (self.index+1)%len(self.files)
            self.update_plot()
        elif event.key== 'left':
            self.index= (self.index-1)%len(self.files)
            self.update_plot()
        elif event.key== 'q':
            plt.close(self.fig)

if __name__=="__main__":
    dataset_path= "./mini_dataset"
    files= load_dataset(dataset_path)
    compute_dataset_rmse(files)
    PhonemeNavigator(files)