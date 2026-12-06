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
        window='hann', nperseg=L,   # Hann window w[n] of length L
        noverlap=L-H,               # neighboring frames share L-H samples: hop H
        nfft=Nfft,                  # FFT length (zero padding of each frame)
        detrend=False,              # use the frames as they are (no mean removed)
        scaling='spectrum',         # together with mode='magnitude':
        mode='magnitude')           #   |FFT of the frame| divided by sum(w)
    return f_S, t_S, S

def plot_spectrogram(x, L, H, Nfft, fmax, title=""):
    f_S, t_S, S = spectrogram(x, L, H, Nfft)
    S_dB = 20*np.log10(S/np.max(S) + 1e-12)   # dB relative to the largest value
    plt.figure()
    plt.pcolormesh(t_S, f_S, S_dB, vmin=-60, vmax=0, shading="auto")
    plt.colorbar(label="dB")
    plt.ylim(0, fmax)
    plt.xlabel("time (s)"); plt.ylabel("frequency (Hz)"); plt.title(title)
    return f_S, t_S, S


# block 1: the DFT by its definition, eq. (3), versus the FFT
N = 4096
x = twinkle[:N]
n = np.arange(N)
X_loop = np.zeros(N, dtype=complex)
for k in range(N):
    X_loop[k] = np.sum(x[n] * np.exp(-2j * np.pi * k * n / N))  # the DFT sum in eq. (3), bin k
X_fft = np.fft.fft(x) # this one is numpy's np.fft.fft of x
print(np.allclose(X_loop, X_fft))

# block 2: The spectrum of the A4 note.
t = np.arange(fs)/fs
a4 = additive(t, 440.0, amps)
N = len(a4)
X = np.fft.fft(a4) # FFT of a4
f = np.fft.fftfreq(N, Ts) # bin frequencies (Hz) using np.fft.fftfreq
plt.stem(f, np.abs(X)/N)
plt.xlabel("frequency (Hz)"); plt.ylabel("|X[k]|/N"); plt.show()

# # block 3: inverse FFT
xr = np.fft.ifft(X) # np.fft.ifft of X
print(np.allclose(xr, a4), np.max(np.abs(np.imag(xr))))