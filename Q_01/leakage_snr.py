import scipy.io.wavfile as wav
import numpy as np
import matplotlib.pyplot as plt
import os

#window functions
def apply_window(signal, window_type):
    n= len(signal)
    if window_type== "rectangular":
        return signal
    elif window_type== "hamming":
        return signal* np.hamming(n)
    elif window_type== "hanning":
        return signal* np.hanning(n)

#compute fft functiona
def compute_fft(signal, NFFT=1024):
    fft= np.fft.rfft(signal, NFFT)
    magnitude= np.abs(fft)
    return magnitude

def compute_snr(original,windowed):
    noise =original-windowed
    signal_power=np.sum(original**2)
    noise_power= np.sum(noise**2)+1e-8
    return 10* np.log10(signal_power/noise_power)

def load_dataset(folder):
    files=[]
    for root, _, filenames in os.walk(folder):
        for file in filenames:
            if file.endswith(".wav"):
                files.append(os.path.join(root, file))
    return sorted(files)

class LeakageNavigator:
    def __init__(self, files):
        self.files= files
        self.index= 0
        self.fig, self.ax= plt.subplots()
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.update_plot()
        plt.show()

    def update_plot(self):
        self.ax.clear()
        file_path=self.files[self.index]
        sr,signal= wav.read(file_path)
        signal= signal.astype(float)
        signal= signal / np.max(np.abs(signal))
        signal= signal[:16000]
        windows= ["rectangular", "hamming", "hanning"]
        snr_values= {}
        for window in windows:
            windowed= apply_window(signal, window)
            spectrum= compute_fft(windowed)
            spectrum= spectrum / np.max(spectrum)
            spectrum_db= 20*np.log10(spectrum+1e-8)
            self.ax.plot(spectrum_db[:200], label=window)
            snr_values[window]=compute_snr(signal, windowed)
        title = f"{os.path.basename(file_path)} ({self.index+1}/{len(self.files)})\n"
        for k,v in snr_values.items():
            title+= f"{k}: {v:.2f} dB  |  "
        self.ax.set_title(title)
        self.ax.set_xlabel("Frequency Bin")
        self.ax.set_ylabel("Magnitude (dB)")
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
    #lets prepare this signal for this analysis
    dataset_path= "./mini_dataset"
    files= load_dataset(dataset_path)
    LeakageNavigator(files)