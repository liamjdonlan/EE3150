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

# =====================================================================
# Part 4 helpers: overlays, labels, and saving
# =====================================================================
L0, H0, NFFT = 512, 128, 4096    # Tasks 4.1 and 4.2

def f_inst_up(t):
    # instantaneous frequency of chirp
    return f_start + beta*t

def f_inst_down(t):
    # instantaneous frequency of chirp_down
    return f_end - beta*t

def overlay_fi(f_i, label):
    # white dashed instantaneous-frequency line over the spectrogram
    plt.plot(t_chirp, f_i(t_chirp), "w--", lw=1.2, label=label)

def finish(filename):
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)

# =====================================================================
# Task 4.1: Reading a spectrogram
# =====================================================================
plot_spectrogram(chirp, L0, H0, NFFT, fs/2,
                 f"Spectrogram of chirp (L = {L0}, H = {H0}, Nfft = {NFFT})")
overlay_fi(f_inst_up, r"$f_i(t) = f_{start} + \beta t$")
finish("chirp_spectrogram.png")

chirp_down = np.flip(chirp)

plot_spectrogram(chirp_down, L0, H0, NFFT, fs/2,
                 f"Spectrogram of chirp_down (L = {L0}, H = {H0}, Nfft = {NFFT})")
overlay_fi(f_inst_down, r"$f_{end} - \beta t$")
finish("flipped_chirp_spectrogram.png")

# FFT magnitudes of the two chirps
N = len(chirp)
f = np.fft.fftfreq(N, Ts)
pos = f >= 0
X_up = np.fft.fft(chirp)
X_down = np.fft.fft(chirp_down)
print("max | |X_up| - |X_down| |:", np.max(np.abs(np.abs(X_up) - np.abs(X_down))))

plt.figure()
plt.plot(f[pos], np.abs(X_up[pos]), label="|X| of chirp")
plt.xlabel("frequency (Hz)"); plt.ylabel("|X[k]|")
plt.title("FFT magnitude of chirp")
finish("chirp_fft_magnitude.png")

plt.figure()
plt.plot(f[pos], np.abs(X_down[pos]), color="tab:orange", label="|X| of chirp_down")
plt.xlabel("frequency (Hz)"); plt.ylabel("|X[k]|")
plt.title("FFT magnitude of chirp_down")
finish("flipped_chirp_fft_magnitude.png")

# Play audio
play_wav(chirp)
play_wav(chirp_down)

# =====================================================================
# Task 4.2: Spectrograms of the Part 3 outputs
# =====================================================================
# Low-passed chirp (Task 3.1 filter)
fc = 1000.0
N = len(chirp)
X = np.fft.fft(chirp)
f = np.fft.fftfreq(N, Ts)
H = np.zeros(N)
H[np.abs(f) <= fc] = 1   # set H to 1 wherever |f| <= fc
Y = H*X                  # multiply bin by bin
y_lp = np.fft.ifft(Y)    # inverse FFT
print("max |imag(y_lp)|:", np.max(np.abs(np.imag(y_lp))))
y_lp = np.real(y_lp)

plot_spectrogram(y_lp, L0, H0, NFFT, fs/2,
                 f"Spectrogram of low-passed chirp y_lp (L = {L0}, H = {H0}, Nfft = {NFFT})")
overlay_fi(f_inst_up, r"$f_i(t) = f_{start} + \beta t$")
plt.axhline(fc, color="r", ls=":", lw=1.2, label=r"cutoff $f_c$ = 1000 Hz")
finish("y_lp_spectrogram.png")

# Twinkle (Task 3.2 filter)
N = len(noisy_twinkle)
X = np.fft.fft(noisy_twinkle)
f = np.fft.fftfreq(N, Ts)
fc = 200.0
H = np.ones(N)
H[np.abs(f) < fc] = 0
Y = H*X
y_hp = np.real(np.fft.ifft(Y))

plot_spectrogram(noisy_twinkle, L0, H0, NFFT, 1000,
                 f"Spectrogram of noisy_twinkle (L = {L0}, H = {H0}, Nfft = {NFFT})")
plt.tight_layout(); plt.savefig("noisy_twinkle_spectrogram.png", dpi=150)

plot_spectrogram(y_hp, L0, H0, NFFT, 1000,
                 f"Spectrogram of high-passed twinkle, fc = 200 Hz (L = {L0}, H = {H0}, Nfft = {NFFT})")
plt.tight_layout(); plt.savefig("filtered_twinkle_spectrogram.png", dpi=150)

# =====================================================================
# Task 4.3: Choosing the frame length (H = L/4)
# =====================================================================
for L in (64, 512, 4096):
    plot_spectrogram(chirp, L, L//4, NFFT, fs/2,
                     f"Spectrogram of chirp, L = {L} (H = {L//4}, Nfft = {NFFT})")
    overlay_fi(f_inst_up, r"$f_i(t) = f_{start} + \beta t$")
    finish(f"chirp_spectrogram_L_{L}.png")

for L in (512, 4096):
    plot_spectrogram(twinkle, L, L//4, NFFT, fs/2,
                     f"Spectrogram of twinkle, L = {L} (H = {L//4}, Nfft = {NFFT})")
    plt.tight_layout(); plt.savefig(f"twinkle_spectrogram_L_{L}.png", dpi=150)

plt.show()