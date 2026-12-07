import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io import wavfile

fs = 8192
Ts = 1.0/fs


# =====================================================================
# Provided functions
# =====================================================================
def additive(t, f, amps):
    y = np.zeros_like(t)
    for m in range(len(amps)):
        k = m + 1
        if k*f < fs/2:
            y = y + amps[m]*np.sin(2*np.pi*k*f*t)
    return y


def envelope(t, t_a=0.01, tau_d=0.15):
    return np.where(t < t_a, t/t_a, np.exp(-(t-t_a)/tau_d))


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


# =====================================================================
# Create Twinkle and add the hum
# =====================================================================
amps = np.zeros(20)
for m in range(20):
    amps[m] = 1.0/(m + 1)

freqs = {"C4": 261.63, "D4": 293.66, "E4": 329.63,
         "F4": 349.23, "G4": 392.00, "A4": 440.00}

song = [("C4", 0.5), ("C4", 0.5), ("G4", 0.5), ("G4", 0.5),
        ("A4", 0.5), ("A4", 0.5), ("G4", 1.0),
        ("F4", 0.5), ("F4", 0.5), ("E4", 0.5), ("E4", 0.5),
        ("D4", 0.5), ("D4", 0.5), ("C4", 1.0)]

clip = []
for name, dur in song:
    tn = np.arange(0, dur, Ts)
    note = additive(tn, freqs[name], amps)
    clip.append(note*envelope(tn, tau_d=0.15))

twinkle = np.concatenate(clip)
twinkle = twinkle/np.max(np.abs(twinkle))

tt = np.arange(len(twinkle))/fs

hum = (0.2*np.cos(2*np.pi*60*tt)
       + 0.15*np.cos(2*np.pi*120*tt)
       + 0.1*np.cos(2*np.pi*180*tt))*fade(len(tt))

noisy_twinkle = twinkle + hum


# =====================================================================
# Task 3.2
# =====================================================================
play_wav(noisy_twinkle)

N = len(noisy_twinkle)
X = np.fft.fft(noisy_twinkle)
f = np.fft.fftfreq(N, Ts)
pos = f >= 0

# Original spectrum
plt.figure()
plt.plot(f[pos], np.abs(X[pos]), label="Noisy Twinkle")
plt.xlim(0, 600)
plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT magnitude")
plt.legend()
plt.tight_layout()
plt.savefig("task32_noisy_spectrum.png")
plt.show()

# High-pass filter
fc = 200.0
H = np.ones(N)
H[np.abs(f) < fc] = 0
Y = H*X
y_hp = np.real(np.fft.ifft(Y))

play_wav(y_hp)

# Filtered spectrum
plt.figure()
plt.plot(f[pos], np.abs(Y[pos]), label="Filtered Twinkle")
plt.xlim(0, 600)
plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT magnitude")
plt.legend()
plt.tight_layout()
plt.savefig("task32_filtered_spectrum.png")
plt.show()

# Save both audio clips
wavfile.write("noisy_twinkle.wav", fs,
              np.float32(noisy_twinkle/np.max(np.abs(noisy_twinkle))))

wavfile.write("filtered_twinkle.wav", fs,
              np.float32(y_hp/np.max(np.abs(y_hp))))

print("Saved both plots and both audio clips.")