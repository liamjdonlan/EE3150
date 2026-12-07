import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sounddevice as sd

# =====================================================================
# Provided code
# =====================================================================
fs = 8192
Ts = 1.0/fs

def additive(t, f, amps):
    y = np.zeros_like(t)
    for m in range(len(amps)):
        k = m + 1
        if k*f < fs/2:
            y = y + amps[m]*np.sin(2*np.pi*k*f*t)
    return y

def envelope(t, t_a=0.01, tau_d=0.15):
    return np.where(t < t_a, t/t_a, np.exp(-(t - t_a)/tau_d))

def fade(N):
    Lf = int(0.01*fs)
    g = np.ones(N)
    ramp = 0.5 - 0.5*np.cos(np.pi*np.arange(Lf)/Lf)
    g[:Lf] = ramp
    g[N-Lf:] = np.flip(ramp)
    return g

def play_wav(x):
    y = x/np.max(np.abs(x))
    sd.play(y.astype(np.float32), fs)
    sd.wait()

# Instrument harmonics
amps = np.zeros(20)
for m in range(20):
    amps[m] = 1.0/(m + 1)

# Twinkle, Twinkle, Little Star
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

# Chirp signal
f_start, f_end, T_c = 200.0, 2000.0, 2.0
beta = (f_end - f_start)/T_c
t_chirp = np.arange(int(T_c*fs))/fs

chirp = np.cos(
    2*np.pi*(f_start*t_chirp + 0.5*beta*t_chirp**2)
)*fade(len(t_chirp))

# Twinkle with power-line hum
tt = np.arange(len(twinkle))/fs
hum = (0.2*np.cos(2*np.pi*60*tt)
       + 0.15*np.cos(2*np.pi*120*tt)
       + 0.1*np.cos(2*np.pi*180*tt))*fade(len(tt))

noisy_twinkle = twinkle + hum

def spectrogram(x, L, H, Nfft):
    f_S, t_S, S = signal.spectrogram(
        x, fs,
        window="hann", nperseg=L,
        noverlap=L-H,
        nfft=Nfft,
        detrend=False,
        scaling="spectrum",
        mode="magnitude")
    return f_S, t_S, S

def plot_spectrogram(x, L, H, Nfft, fmax, title=""):
    f_S, t_S, S = spectrogram(x, L, H, Nfft)
    S_dB = 20*np.log10(S/np.max(S) + 1e-12)
    plt.figure()
    plt.pcolormesh(t_S, f_S, S_dB, vmin=-60, vmax=0,
                   shading="auto")
    plt.colorbar(label="dB")
    plt.ylim(0, fmax)
    plt.xlabel("time (s)")
    plt.ylabel("frequency (Hz)")
    plt.title(title)
    return f_S, t_S, S


# =====================================================================
# Task 3.1
# =====================================================================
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
play_wav(chirp)          # original chirp
play_wav(y_lp)           # low-pass filtered chirp
pos = f >= 0

# Plot the original and filtered spectra
plt.figure()
plt.plot(f[pos], np.abs(X[pos]), label="|X[k]|")
plt.plot(f[pos], np.abs(Y[pos]), label="|Y[k]|")
plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT magnitude")
plt.legend()
plt.show()

# Plot y_lp versus t_chirp with a vertical line at tc
tc = (fc-f_start)/beta
plt.figure()
plt.plot(t_chirp, y_lp, label="Filtered chirp")
plt.axvline(tc, color="red", linestyle="--", label="tc")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

H2 = np.ones(N)
H2[f > fc] = 0.0         # removes only the POSITIVE frequencies above fc
y2 = np.fft.ifft(H2*X)
print("max |imag(y2)|:", np.max(np.abs(np.imag(y2))))