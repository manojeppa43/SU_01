import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import os

def framing(signal, sr, frame_size=0.025, stride=0.01):
    frame_len= int(frame_size*sr)
    step= int(stride*sr)
    frames= []
    for i in range(0, len(signal)-frame_len,step):
        frames.append(signal[i:i +frame_len])
    return np.array(frames),frame_len,step

def compute_energy(frames):
    return np.sum(frames**2,axis=1)

def compute_zcr(frames):
    zcr=[]
    for frame in frames:
        crossings=np.sum(np.abs(np.diff(np.sign(frame))))/2
        zcr.append(crossings/len(frame))
    return np.array(zcr)

def compute_cepstrum(frame):
    spectrum= np.fft.fft(frame)
    log_mag= np.log(np.abs(spectrum)+1e-8)
    cep= np.fft.ifft(log_mag)
    return np.real(cep)

def cepstral_feature(frames):
    ratios= []
    for frame in frames:
        cep= compute_cepstrum(frame)
        low= np.sum(np.abs(cep[:20]))
        high= np.sum(np.abs(cep[20:100]))
        ratios.append(high / (low + 1e-8))
    return np.array(ratios)

def classify_voiced_unvoiced(frames):
    energy= compute_energy(frames)
    zcr= compute_zcr(frames)
    cep_ratio= cepstral_feature(frames)
    energy= energy/np.max(energy)
    zcr= zcr/np.max(zcr)
    cep_ratio= cep_ratio/np.max(cep_ratio)
    labels= []
    for e,z,c in zip(energy,zcr,cep_ratio):
        if (e >0.3 and z <0.5 and c >0.3):
            labels.append(1)
        else:
            labels.append(0)
    return np.array(labels),energy,zcr,cep_ratio

def load_dataset(folder):
    files= []
    for root,_,filenames in os.walk(folder):
        for file in filenames:
            if file.endswith(".wav"):
                files.append(os.path.join(root,file))
    return sorted(files)


class VoicedNavigator:
    def __init__(self, files):
        self.files= files
        self.index= 0
        self.fig, self.ax= plt.subplots(2,1,figsize=(10,6))
        self.fig.canvas.mpl_connect('key_press_event',self.on_key)
        self.update_plot()
        plt.tight_layout()
        plt.show()

    def update_plot(self):
        for a in self.ax:
            a.clear()
        file_path= self.files[self.index]
        sr, signal= wav.read(file_path)
        signal= signal.astype(float)
        signal= signal/np.max(np.abs(signal))
        frames,frame_len,step= framing(signal,sr)
        labels,energy,zcr,cep= classify_voiced_unvoiced(frames)
        time= np.arange(len(signal))/sr
        frame_time= np.arange(len(labels))*step/sr
        self.ax[0].plot(time,signal)
        self.ax[0].set_title(f"{os.path.basename(file_path)} ({self.index+1}/{len(self.files)})")
        self.ax[0].set_ylabel("Amplitude")
        self.ax[1].plot(frame_time, labels, label="Voiced=1 / Unvoiced=0")
        self.ax[1].plot(frame_time, energy, '--', label="Energy")
        self.ax[1].plot(frame_time, zcr, '--', label="ZCR")
        self.ax[1].plot(frame_time, cep, '--', label="Cepstrum Ratio")
        self.ax[1].set_xlabel("Time (s)")
        self.ax[1].set_ylabel("Features")
        self.ax[1].legend()
        self.fig.canvas.draw_idle()

    def on_key(self,event):
        if event.key== 'right':
            self.index= (self.index+1)%len(self.files)
            self.update_plot()
        elif event.key== 'left':
            self.index =(self.index-1)%len(self.files)
            self.update_plot()
        elif event.key== 'q':
            plt.close(self.fig)

if __name__ == "__main__":
    dataset_path= "./mini_dataset"
    files= load_dataset(dataset_path)
    VoicedNavigator(files)