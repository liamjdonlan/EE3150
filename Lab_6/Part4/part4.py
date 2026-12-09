import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sounddevice as sd

# =====================================================================
# Provided code
# =====================================================================
fs = 8192                         # sampling rate (Hz), as in prior labs
Ts = 1.0/fs                       # sampling period (s)

def additive(t, f, amps):
    # similar to Lab 4; generates a note as sum of harmonics of the fundamental f.
    # amps[m] is the amplitude of harmonic m+1;
    # harmonics at or above fs/2 are skipped.
    y = np.zeros_like(t)
    for m in range(len(amps)):
        k = m + 1
        if k*f < fs/2:
            y = y + amps[m]*np.sin(2*np.pi*k*f*t)
    return y

def envelope(t, t_a=0.01, tau_d=0.15):
    # Lab 4 envelope
    return np.where(t < t_a, t/t_a, np.exp(-(t - t_a)/tau_d))

def fade(N):
    # implements the raised cosine to ramp up/down and remove clicks
    Lf = int(0.01*fs)
    g = np.ones(N)
    ramp = 0.5 - 0.5*np.cos(np.pi*np.arange(Lf)/Lf)
    g[:Lf] = ramp
    g[N-Lf:] = np.flip(ramp)
    return g

def play_wav(x):
    # scale and play x
    y = x/np.max(np.abs(x))
    sd.play(y.astype(np.float32), fs)
    sd.wait()

# instrument: every harmonic, with amplitude 1/(harmonic number)
amps = np.zeros(20)
for m in range(20):
    amps[m] = 1.0/(m + 1)

# Twinkle, Twinkle, Little Star (Lab 4)
freqs = {"C4": 261.63, "D4": 293.66, "E4": 329.63,
         "F4": 349.23, "G4": 392.00, "A4": 440.00}
song = [("C4", 0.5), ("C4", 0.5), ("G4", 0.5), ("G4", 0.5),
        ("A4", 0.5), ("A4", 0.5), ("G4", 1.0),
        ("F4", 0.5), ("F4", 0.5), ("E4", 0.5), ("E4", 0.5),
        ("D4", 0.5), ("D4", 0.5), ("C4", 1.0)]
clip = []
for name, dur in song:
    tn = np.arange(0, dur, 1.0/fs)
    note = additive(tn, freqs[name], amps)
    clip.append(note*envelope(tn, tau_d=0.15))
twinkle = np.concatenate(clip)
twinkle = twinkle/np.max(np.abs(twinkle))

# the chirp: frequency rises linearly from f_start to f_end over T_c seconds
f_start, f_end, T_c = 200.0, 2000.0, 2.0
beta = (f_end - f_start)/T_c
t_chirp = np.arange(int(T_c*fs))/fs
chirp = np.cos(2*np.pi*(f_start*t_chirp + 0.5*beta*t_chirp**2))*fade(len(t_chirp))

# Twinkle recorded with power-line hum at 60, 120, and 180 Hz
tt = np.arange(len(twinkle))/fs
hum = (0.2*np.cos(2*np.pi*60*tt) + 0.15*np.cos(2*np.pi*120*tt)
       + 0.1*np.cos(2*np.pi*180*tt))*fade(len(tt))
noisy_twinkle = twinkle + hum


def spectrogram(x, L, H, Nfft):
    # the spectrogram S[k, m] defined in the Fundamentals
    f_S, t_S, S = signal.spectrogram(
        x, fs,
        window='hann', nperseg=L, # Hann window w[n] of length L
        noverlap=L-H, # neighboring frames share L-H samples: hop H
        nfft=Nfft, # FFT length (zero padding of each frame)
        detrend=False, # use the frames as they are (no mean removed)
        scaling='spectrum', # together with mode='magnitude':
        mode='magnitude') # |FFT of the frame| divided by sum(w)
    return f_S, t_S, S

def plot_spectrogram(x, L, H, Nfft, fmax, title=""):
    f_S, t_S, S = spectrogram(x, L, H, Nfft)
    S_dB = 20*np.log10(S/np.max(S) + 1e-12) # dB relative to the largest value
    plt.figure()
    plt.pcolormesh(t_S, f_S, S_dB, vmin=-60, vmax=0, shading="auto")
    plt.colorbar(label="dB")
    plt.ylim(0, fmax)
    plt.xlabel("time (s)"); plt.ylabel("frequency (Hz)"); plt.title(title)

    return f_S, t_S, S

# 4.1 
# Create graphs
plot_spectrogram(chirp, 512, 128, 4096, fs/2, "Chirp Spectrogram")

plt.show()

chirp_down = np.flip(chirp)

plot_spectrogram(chirp_down, 512, 128, 4096, fs/2, "Flipped Chirp Spectrogram")

plt.show()

X = np.fft.fft(chirp)
N = len(chirp)
f = np.fft.fftfreq(N, Ts)
pos = f >= 0

plt.plot(f[pos], np.abs(X[pos]), label="Chirp FFT Magnitude Graph")

plt.show()

X = np.fft.fft(chirp_down)
N = len(chirp_down)
f = np.fft.fftfreq(N, Ts)
pos = f >= 0

plt.plot(f[pos], np.abs(X[pos]), label="Flipped Chirp FFT Magnitude Graph")

plt.show()

# Play audio
play_wav(chirp)
play_wav(chirp_down)

# 4.2
# Low passed chirp
fc = 1000.0
N = len(chirp)
X = np.fft.fft(chirp)
f = np.fft.fftfreq(N, Ts)
H = np.zeros(N)
H[np.abs(f) <= fc] = 1   # set H to 1 wherever |f| <= fc
Y = H*X                 # multiply bin by bin
y_lp = np.fft.ifft(Y)    # inverse FFT
print("max |imag(y_lp)|:", np.max(np.abs(np.imag(y_lp))))
y_lp = np.real(y_lp)
pos = f >= 0

plot_spectrogram(y_lp, 512, 128, 4096, fs/2, "Y_lp Spectrogram Graph")

plt.show()

# Twinkle
N = len(noisy_twinkle)
X = np.fft.fft(noisy_twinkle)
f = np.fft.fftfreq(N, Ts)
pos = f >= 0

fc = 200.0
H = np.ones(N)
H[np.abs(f) < fc] = 0
Y = H*X
y_hp = np.real(np.fft.ifft(Y))

plot_spectrogram(noisy_twinkle, 512, 128, 4096, fs/2, "Noisy Twinkle Spectrogram Graph")

plt.show()

plot_spectrogram(y_hp, 512, 128, 4096, fs/2, "Filtered Twinkle Spectrogram Graph")

# 4.3
plot_spectrogram(chirp, 512, 64, 4096, fs/2, "Chirp Spectrogram L = 64")

plt.show()

plot_spectrogram(chirp, 512, 512, 4096, fs/2, "Chirp Spectrogram L = 512")

plt.show()

plot_spectrogram(chirp, 512, 4096, 4096, fs/2, "Chirp Spectrogram L = 4096")

plt.show()

plot_spectrogram(twinkle, 512, 512, 4096, fs/2, "Twinkle Spectrogram L = 512")

plt.show()

plot_spectrogram(twinkle, 512, 4096, 4096, fs/2, "Twinkle Spectrogram L = 4096")

plt.show()