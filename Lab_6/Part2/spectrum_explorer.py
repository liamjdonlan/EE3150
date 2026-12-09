import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, TextBox

# Spectrum explorer:
# x(t) = cos(2*pi*f1*t) + a*cos(2*pi*(f1+df)*t + phi), N samples at fs.

fs = 8192
Ts = 1.0/fs

fmin, fmax = 150, 450
fd = np.linspace(fmin, fmax, 6001)      # fine grid for X_T (0.05 Hz spacing)


def window_transform(f, T, window):
    # W_T for the rectangular window, W_H for Hann, with u = wT/(2pi) = fT.
    u = f*T
    if window == "Hann":
        core = 0.5*np.sinc(u) + 0.25*np.sinc(u - 1) + 0.25*np.sinc(u + 1)
    else:
        core = np.sinc(u)
    return T*core*np.exp(-1j*np.pi*u)


def analytic_XT(f, T, window, tones):
    # One pair of window-transform copies per tone (amplitude A, freq f0, phase ph):
    # A*cos(2*pi*f0*t + ph) -> (A/2)e^{j ph} W(f - f0) + (A/2)e^{-j ph} W(f + f0)
    XT = np.zeros_like(f, dtype=complex)
    for A, f0, ph in tones:
        XT += 0.5*A*np.exp(1j*ph)*window_transform(f - f0, T, window)
        XT += 0.5*A*np.exp(-1j*ph)*window_transform(f + f0, T, window)
    return XT


def to_dB(v):
    return 20*np.log10(np.maximum(v, 1e-10))


fig = plt.figure(figsize=(12, 8))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.53])
l_mark, = ax.plot([], [], "o", ms=5, label=r"$T_s|X[k]|$, no padding")
l_pad, = ax.plot([], [], "-", lw=1.2, label="zero-padded FFT")
l_ana, = ax.plot([], [], "--", lw=1.2, label=r"analytic $|X_T(j2\pi f)|$")
v1 = ax.axvline(0, ls="--", color="gray", lw=0.8)
v2 = ax.axvline(0, ls="--", color="gray", lw=0.8)
ax.set_xlim(fmin, fmax)
ax.set_ylim(-100, 5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Magnitude (dB, re analytic peak)")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")


textboxes = []      # keep references so the widgets stay alive
syncing = [False]   # guard against slider <-> text box feedback loops


def make_slider(y, label, lo, hi, init, step, integer=False):
    # Slider plus a text box on its right where an exact value can be typed.
    # The text box accepts numbers or simple expressions such as pi/2 or 261.63+32.03.
    sax = fig.add_axes([0.40, y, 0.45, 0.03])
    s = Slider(sax, label, lo, hi, valinit=init, valstep=step)
    s.valtext.set_visible(False)

    tax = fig.add_axes([0.87, y, 0.09, 0.03])
    fmt = (lambda v: f"{int(round(v))}") if integer else (lambda v: f"{v:.6g}")
    tb = TextBox(tax, "", initial=fmt(init), textalignment="center")

    def on_submit(text):
        if syncing[0]:
            return
        try:
            v = float(eval(text, {"__builtins__": {}}, {"pi": np.pi}))
        except Exception:
            v = s.val                     # bad entry: restore the current value
        v = min(max(v, lo), hi)           # clip to the slider range
        if integer:
            v = int(round(v))
        syncing[0] = True
        tb.set_val(fmt(v))
        syncing[0] = False
        s.set_val(v)                      # exact value, not snapped to valstep

    def on_slide(v):
        if syncing[0]:
            return
        syncing[0] = True
        tb.set_val(fmt(v))
        syncing[0] = False

    tb.on_submit(on_submit)
    s.on_changed(on_slide)
    textboxes.append(tb)
    return s


s_f1 = make_slider(0.31, r"$f_1$ (Hz)", 200, 350, 261.63, 0.01)
s_df = make_slider(0.265, r"$\Delta f$ (Hz)", 0, 60, 32.03, 0.01)
s_lev = make_slider(0.22, r"$20\log_{10}a$ (dB)", -80, 0, -40, 0.5)
s_phi = make_slider(0.175, r"$\phi$ (rad)", 0, 2*np.pi, 0, 0.01)
s_N = make_slider(0.13, r"$N$", 64, 4096, 1024, 1, integer=True)
s_pad = make_slider(0.085, r"$N_{pad}/N$", 1, 64, 16, 1, integer=True)

rax = fig.add_axes([0.02, 0.25, 0.12, 0.10])
radio = RadioButtons(rax, ("Rectangular", "Hann"))
rax.set_title("Window", fontsize=10)

readout = fig.text(0.02, 0.21, "", va="top", family="monospace", fontsize=9)


def update(_=None):
    f1 = s_f1.val
    f2 = f1 + s_df.val
    a = 10**(s_lev.val/20)
    phi = s_phi.val
    N = int(s_N.val)
    Npad = int(s_pad.val)*N
    window = radio.value_selected
    T = N*Ts

    n = np.arange(N)
    t = n*Ts
    x = np.cos(2*np.pi*f1*t) + a*np.cos(2*np.pi*f2*t + phi)
    if window == "Hann":
        x = x*(0.5 - 0.5*np.cos(2*np.pi*n/N))

    # FFT without padding
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, Ts)
    # Zero-padded FFT, nonnegative frequencies only
    Xpad = np.fft.rfft(x, Npad)
    fpad = np.fft.rfftfreq(Npad, Ts)
    # Analytic transform on the fine grid
    XT = analytic_XT(fd, T, window, [(1.0, f1, 0.0), (a, f2, phi)])

    ref = np.max(np.abs(XT))            # same scale for all three curves
    keep = (f >= fmin) & (f <= fmax)
    kp = (fpad >= fmin) & (fpad <= fmax)
    l_mark.set_data(f[keep], to_dB(Ts*np.abs(X[keep])/ref))
    l_pad.set_data(fpad[kp], to_dB(Ts*np.abs(Xpad[kp])/ref))
    l_ana.set_data(fd, to_dB(np.abs(XT)/ref))
    v1.set_xdata([f1, f1])
    v2.set_xdata([f2, f2])

    # Bins with fk >= 0 above 1% of the largest bin
    absX = np.abs(X)
    count = np.sum(absX[f >= 0] > 0.01*np.max(absX))

    # Largest zero-padded bin and the -6 dB (half-max) width of its peak:
    # walk out from the peak until the spectrum drops below half.
    mag = np.abs(Xpad)
    kmax = np.argmax(mag)
    half = 0.5*mag[kmax]
    below_lo = np.nonzero(mag[:kmax] < half)[0]
    below_hi = np.nonzero(mag[kmax:] < half)[0]
    lo = below_lo[-1] + 1 if below_lo.size else 0
    hi = kmax + below_hi[0] - 1 if below_hi.size else len(mag) - 1
    width = fpad[hi] - fpad[lo]

    readout.set_text(
        f"bin spacing fs/N : {fs/N:8.3f} Hz\n"
        f"bins > 1% (fk>=0): {count:8d}\n"
        f"largest pad bin  : {fpad[kmax]:8.2f} Hz\n"
        f"-6 dB width      : {width:8.2f} Hz\n"
        f"(1/T = {1/T:.2f} Hz, 2/T = {2/T:.2f} Hz)")
    fig.canvas.draw_idle()


for s in (s_f1, s_df, s_lev, s_phi, s_N, s_pad):
    s.on_changed(update)
radio.on_clicked(update)

update()
plt.show()
