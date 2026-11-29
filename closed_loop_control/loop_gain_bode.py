"""
EE463 Hardware Project - 2-phase interleaved buck, LTC3890-1
Small-signal loop-gain (Bode) model of the closed voltage loop.

What it does
------------
Builds the loop gain T(s) of the peak current-mode controller from the
schematic values and plots its magnitude and phase from 100 Hz to 1 MHz.
It prints the crossover frequency, phase margin and gain margin for
three loads (1.6, 2.4 and 4.8 ohm).

    T(s) = H_FB(s) * gm * Z_ITH(s) * G_i * Z_OUT(s) * H_e(s)

    H_FB   feedback divider RB1/RA1 with feed-forward capacitor CC1
    gm     LTC3890-1 error-amplifier transconductance (2 mS, datasheet)
    Z_ITH  compensation network on the ITH pin: (RC1 + CC3) || CC2
    G_i    ITH voltage -> total inductor current gain (2 phases)
    Z_OUT  load resistor || output capacitors (ceramic + electrolytic)
    H_e    sampling double pole of the current loop at f_sw / 2

Assumptions (also stated in the report)
---------------------------------------
* Current-sense gain: the datasheet gives V_SENSE(max) = 75 mV typical; the
  ITH range that maps to it is read from the "Maximum current sense voltage
  vs ITH voltage" graph as about 0.9 V, so A_cs = 75 mV / 0.9 V.
* Ceramic output capacitors are taken at their DC-bias-derated value
  (4 x 22 uF -> about 40 uF total at 12 V).
* Quality factor of the sampling double pole is assumed Q = 0.6.
These make the result an analytical estimate, not a measurement. The
LTspice transient simulation (buck_closed_loop.net) is the cross-check.

Run:  python loop_gain_bode.py      (needs numpy and matplotlib)
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------- schematic values ----------------
RB1, RA1, CC1 = 140e3, 10e3, 22e-12      # feedback divider + feed-forward
RC1, CC3, CC2 = 10e3, 2.2e-9, 47e-12     # ITH compensation
R_SENSE = 10e-3                           # RS1, RS2
N_PHASES = 2
F_SW = 130e3                              # set by RFREQ1 = 28.0 k

C_CER, ESR_CER = 40e-6, 0.75e-3           # 4 x 22 uF X7R, derated, in parallel
C_EL, ESR_EL = 470e-6, 40e-3              # C10, low-ESR electrolytic

# ---------------- controller parameters ----------------
GM = 2e-3                                 # error amplifier gm (datasheet)
A_CS = 0.075 / 0.9                        # sense voltage per ITH volt (from graph)
G_I = N_PHASES * A_CS / R_SENSE           # A of inductor current per V of ITH
Q_SAMPLE = 0.6


def loop_gain(f, r_load):
    s = 2j * np.pi * f
    h_fb = RA1 / (RA1 + RB1 / (1 + s * RB1 * CC1))
    z_ith = 1 / (1 / (RC1 + 1 / (s * CC3)) + s * CC2)
    z_cer = 1 / (s * C_CER) + ESR_CER
    z_el = 1 / (s * C_EL) + ESR_EL
    z_cap = 1 / (1 / z_cer + 1 / z_el)
    z_out = 1 / (1 / r_load + 1 / z_cap)
    wn = np.pi * F_SW
    h_e = 1 / (1 + s / (wn * Q_SAMPLE) + (s / wn) ** 2)
    return h_fb * GM * z_ith * G_I * z_out * h_e


def margins(f, t):
    mag = 20 * np.log10(np.abs(t))
    phase = np.degrees(np.unwrap(np.angle(t)))
    i_c = np.where(mag < 0)[0][0]
    fc, pm = f[i_c], 180 + phase[i_c]
    i_180 = np.where(phase < -180)[0]
    gm_db = -mag[i_180[0]] if len(i_180) else float("inf")
    f180 = f[i_180[0]] if len(i_180) else float("nan")
    return fc, pm, gm_db, f180


if __name__ == "__main__":
    f = np.logspace(2, 6, 20000)
    print(f"Current-loop gain G_i = {G_I:.1f} A/V")
    print(f"{'Load':>10} {'Crossover':>12} {'Phase margin':>14} {'Gain margin':>14}")
    for r_load, label in ((1.6, "1.6 ohm"), (2.4, "2.4 ohm"), (4.8, "4.8 ohm")):
        fc, pm, gm_db, _ = margins(f, loop_gain(f, r_load))
        print(f"{label:>10} {fc/1e3:>9.1f} kHz {pm:>12.0f} deg {gm_db:>11.1f} dB")

    t = loop_gain(f, 2.4)
    fc, pm, gm_db, f180 = margins(f, t)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax1.semilogx(f, 20 * np.log10(np.abs(t)))
    ax1.axhline(0, color="grey", ls="--")
    ax1.axvline(fc, color="grey", ls=":")
    ax1.set_ylabel("Gain (dB)")
    ax1.set_title(f"Loop gain at rated load: crossover {fc/1e3:.1f} kHz, "
                  f"PM {pm:.0f} deg, GM {gm_db:.1f} dB")
    ax1.grid(True, which="both", alpha=0.3)
    ax2.semilogx(f, np.degrees(np.unwrap(np.angle(t))))
    ax2.axhline(-180, color="grey", ls="--")
    ax2.axvline(fc, color="grey", ls=":")
    ax2.set_ylabel("Phase (deg)")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("loop_gain_bode.png", dpi=150)
    print("Saved loop_gain_bode.png")
