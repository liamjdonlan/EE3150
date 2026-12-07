import numpy as np
import matplotlib.pyplot as plt

fs = 8192
Ts = 1.0/fs

# Part 1: Compare the two windows for C4.
N = 1024
T = N*Ts
t = np.arange(N)*Ts
f0 = 261.63
x = np.cos(2*np.pi*f0*t)

hann = 0.5 - 0.5*np.cos(2*np.pi*np.arange(N)/N)

X = np.fft.fft(x, 64*N)
Xhann = np.fft.fft(x*hann, 64*N)
f = np.fft.fftfreq(64*N, Ts)

mag = np.abs(X)/np.max(np.abs(X))
mag_hann = np.abs(Xhann)/np.max(np.abs(Xhann))
dB = 20*np.log10(np.maximum(mag, 1e-12))
dB_hann = 20*np.log10(np.maximum(mag_hann, 1e-12))
keep = (f >= 150) & (f <= 400)

plt.figure()
plt.plot(f[keep], dB[keep], label="Rectangular")
plt.plot(f[keep], dB_hann[keep], label="Hann")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.ylim(-100, 5)
plt.legend()
plt.tight_layout()
plt.savefig("task23_windows.png", dpi=220)
plt.show()

# Measure the half-peak widths and highest sidelobes.
half = keep & (mag >= 0.5)
half_hann = keep & (mag_hann >= 0.5)
width = f[half][-1] - f[half][0]
width_hann = f[half_hann][-1] - f[half_hann][0]

side = keep & (np.abs(f-f0) > 1/T)
side_hann = keep & (np.abs(f-f0) > 2/T)

print("Rectangular width (Hz):", width)
print("Hann width (Hz):", width_hann)
print("Rectangular highest sidelobe (dB):", np.max(dB[side]))
print("Hann highest sidelobe (dB):", np.max(dB_hann[side_hann]))
print("Expected Hann width, 2/T (Hz):", 2/T)

# Part 2: Add a weak D4 tone to C4.
N = 2048
t = np.arange(N)*Ts
fC4 = 261.63
fD4 = 293.66
x = np.cos(2*np.pi*fC4*t) + 0.01*np.cos(2*np.pi*fD4*t)

hann = 0.5 - 0.5*np.cos(2*np.pi*np.arange(N)/N)

X = np.fft.fft(x, 16*N)
Xhann = np.fft.fft(x*hann, 16*N)
f = np.fft.fftfreq(16*N, Ts)

mag = np.abs(X)/np.max(np.abs(X))
mag_hann = np.abs(Xhann)/np.max(np.abs(Xhann))
dB = 20*np.log10(np.maximum(mag, 1e-12))
dB_hann = 20*np.log10(np.maximum(mag_hann, 1e-12))
keep = (f >= 200) & (f <= 350)

plt.figure()
plt.plot(f[keep], dB[keep], label="Rectangular")
plt.plot(f[keep], dB_hann[keep], label="Hann")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.ylim(-100, 5)
plt.legend()
plt.tight_layout()
plt.savefig("task23_weak_tone.png", dpi=220)
plt.show()
