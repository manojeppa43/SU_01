import numpy as np
from scipy.fftpack import dct
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import os

#pre-emphasis function
def pre_emphasis(signal, alpha=0.95):
    emphasized= np.append(signal[0], signal[1:]- alpha* signal[:-1])
    return emphasized

#framing function
def framing(signal, sr, frame_size=0.025, frame_stride=0.01):
    frame_length= int(frame_size* sr) #25ms
    frame_step= int(frame_stride* sr)  #10ms
    signal_length= len(signal)
    num_frames= int(np.ceil(float(abs(signal_length- frame_length))/ frame_step)) +1
    pad_length= num_frames* frame_step+ frame_length
    pad_signal= np.append(signal, np.zeros(pad_length- signal_length))
    indices= np.tile(np.arange(frame_length), (num_frames,1))+\
                np.tile(np.arange(0, num_frames* frame_step, frame_step),
                        (frame_length,1)).T
    frames= pad_signal[indices.astype(np.int32)]
    return frames

# windowing function
def apply_window(frames, window_type="hamming"):
    if window_type== "hamming":
        window= np.hamming(frames.shape[1])
    elif window_type== "hanning":
        window= np.hanning(frames.shape[1])
    else:
        window= np.ones(frames.shape[1]) # rectangular window
    return frames* window

# FFT
def compute_fft(frames, NFFT=512):
    fft= np.fft.rfft(frames, NFFT)
    power= (1.0/ NFFT)* (np.abs(fft)**2)
    return power

#MEL filterbank with log compression
def mel_filterbank(power_spectrum, sr, nfilt=26, NFFT=512):
    low_mel= 0
    high_mel= 2595 *np.log10(1+(sr/2)/700)
    mel_points= np.linspace(low_mel,high_mel, nfilt+2)
    hz_points= 700*(10**(mel_points/2595)-1)
    bins=np.floor((NFFT+1) *hz_points/sr).astype(int)
    fbank= np.zeros((nfilt,int(NFFT/2+1)))
    for m in range(1,nfilt+1):
        f_m_minus =bins[m-1]
        f_m =bins[m]
        f_m_plus =bins[m+1]
        for k in range(f_m_minus,f_m):
            fbank[m-1,k] =(k-f_m_minus)/(f_m-f_m_minus+1e-8)
        for k in range(f_m,f_m_plus):
            fbank[m-1,k] = (f_m_plus-k)/(f_m_plus-f_m+ 1e-8)
    filter_banks = np.dot(power_spectrum,fbank.T)
    filter_banks = np.where(filter_banks == 0,np.finfo(float).eps, 
                            filter_banks)
    return 20* np.log10(filter_banks)

# Discrete cosine transformation
def compute_dct(filter_banks, num_ceps=13):
    mfcc= dct(filter_banks, type=2, axis=1, norm='ortho')
    return mfcc[:,:num_ceps]


def compute_deltas(mfcc, N=2):
    deltas= np.zeros_like(mfcc)
    for t in range(len(mfcc)):
        numerator= 0
        denominator= 0
        for n in range(1,N+1):
            if t+n< len(mfcc) and t-n>= 0:
                numerator+= n*(mfcc[t+n]-mfcc[t-n])
                denominator+= 2*(n**2)
        deltas[t]= numerator/(denominator+1e-8)
    return deltas

#full pipeline function
def compute_mfcc(signal, sr):
    signal= signal.astype(float)
    signal= signal/ np.max(np.abs(signal))
    emphasized= pre_emphasis(signal)
    frames= framing(emphasized, sr)
    windowed= apply_window(frames)
    power= compute_fft(windowed)
    mel= mel_filterbank(power, sr)
    mfcc= compute_dct(mel)
    delta= compute_deltas(mfcc)
    delta2= compute_deltas(delta)
    features= np.hstack([mfcc, delta, delta2])
    return features


def load_dataset(folder):
    files=[]
    for root, _, filenames in os.walk(folder):
        for file in filenames:
            if file.endswith(".wav"):
                files.append(os.path.join(root, file))
    return sorted(files)


# to view all files neatly 
# just my own work to shoow features of many files
class MFCCNavigator:
    def __init__(self,files):
        self.files= files
        self.index= 0
        self.fig,self.ax= plt.subplots()
        self.fig.canvas.mpl_connect('button_press_event',self.next_file)
        self.fig.canvas.mpl_connect('key_press_event',self.on_key)
        self.update_plot()
        plt.show()

    def update_plot(self):
        self.ax.clear()
        file_path= self.files[self.index]
        sr,signal= wav.read(file_path)
        mfcc= compute_mfcc(signal, sr)
        self.ax.imshow(mfcc.T, aspect='auto', origin='lower')
        self.ax.set_title(f"{os.path.basename(file_path)} ({self.index+1}/{len(self.files)})")
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("MFCC Coefficients")
        self.fig.canvas.draw_idle()

    def next_file(self, event):
        self.index= (self.index+1)%len(self.files)
        self.update_plot()

    def on_key(self, event):
        if event.key == 'right':
            self.index = (self.index + 1) % len(self.files)
            self.update_plot()

        elif event.key == 'left':
            self.index = (self.index - 1) % len(self.files)
            self.update_plot()

        elif event.key == 'q':
            plt.close(self.fig)


if __name__=="__main__":
    #lets test it our mini_dataset
    #just click to see the mfcc of various files
    dataset_path= "./mini_dataset"
    files= load_dataset(dataset_path)
    MFCCNavigator(files)