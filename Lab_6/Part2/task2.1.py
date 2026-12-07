import numpy as np
import matplotlib.pyplot as plt

fs = 8192
Ts = 1.0/fs

N = 1024
T = N*Ts
t = np.arange(N)*Ts
f0 = 261.63              # repeat with f0 = 264.0
x = np.cos(2*np.pi*f0*t)

X = np.fft.fft(x)
f = np.fft.fftfreq(N, Ts)

fd = np.arange(100, 450, 0.05)

XTd = (0.5*T*np.sinc((fd-f0)*T)*np.exp(-1j*np.pi*(fd-f0)*T)
       + 0.5*T*np.sinc((fd+f0)*T)*np.exp(-1j*np.pi*(fd+f0)*T))

count = np.sum(np.abs(X[f >= 0]) > 0.01*np.max(np.abs(X)))
print("bins above 1% of the peak:", count)

Xpad = np.fft.fft(x, 16*N)
fpad = np.fft.fftfreq(16*N, Ts)

keep = (f >= 100) & (f <= 450)
kp = (fpad >= 100) & (fpad <= 450)

plt.plot(fd, np.abs(XTd), label="|X_T|, eq. (7)")
plt.plot(fpad[kp], Ts*np.abs(Xpad[kp]), "--", label="zero-padded FFT")
plt.plot(f[keep], Ts*np.abs(X[keep]), "o", label="FFT, N = 1024")

plt.xlabel("frequency (Hz)")
plt.ylabel("Magnitude")
plt.legend()
plt.show()