import numpy as np
import matplotlib.pyplot as plt

fs = 8192
Ts = 1.0/fs

N = 256                 # repeat with N = 512
t = np.arange(N)*Ts

fE4 = 329.63
fF4 = 349.23
x = np.cos(2*np.pi*fE4*t) + np.cos(2*np.pi*fF4*t)

X = np.fft.fft(x)
f = np.fft.fftfreq(N, Ts)

Xpad = np.fft.fft(x, 16384)
fpad = np.fft.fftfreq(16384, Ts)

scale = np.max(np.abs(Xpad))

keep = (f >= 250) & (f <= 450)
kp = (fpad >= 250) & (fpad <= 450)

plt.plot(fpad[kp], np.abs(Xpad[kp])/scale,
         label="Padded to 16384")
plt.plot(f[keep], np.abs(X[keep])/scale,
         "o", label="No padding")

plt.axvline(fE4, color="green", linestyle="--", label="E4")
plt.axvline(fF4, color="red", linestyle="--", label="F4")

plt.xlim(250, 450)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Normalized magnitude")
plt.legend()
plt.show()