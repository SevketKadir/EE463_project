# Closed-loop control simulation (LTC3890-1, 2-phase buck)

Files used for the closed-loop control section of the report
("EE463 – Closed-Loop Control and Simulation").

| File | What it is | How to use it |
| --- | --- | --- |
| `buck_closed_loop.net` | LTspice netlist of the full converter: LTC3890-1 vendor model, both phases, compensation and feedback exactly as in `buck.kicad_sch`. Steps the input through 20, 24, 36 and 48 V and applies a 5 A -> 2.5 A -> 5 A load step. | LTspice: File > Open, set the file type to "All Files", open, press Run (about 10 min). |
| `buck_closed_loop.log` | Measurement results of that run (output voltage, ripple, phase currents, peak inductor current, load-step peak and dip). | Open with Notepad. |
| `buck_waveforms.net` | Same circuit, but saves only V(vout), I(L1), I(L2) from 22 to 30 ms. Used to make the load-step figure. | Same as above. |
| `buck_waveforms.log` | Measurement results of the waveform run. | Open with Notepad. |
| `vout_load_step.csv` | Output-voltage min/max envelope per 20 us, 23.5-30 ms, at each input voltage. Data behind the load-step figure. | Excel or any plotting tool. |
| `loop_gain_bode.py` | Analytical small-signal model of the voltage loop. Prints crossover, phase margin and gain margin, and saves `loop_gain_bode.png`. | `python loop_gain_bode.py` (needs numpy, matplotlib). |

## Key results

| Quantity | Result | Specification |
| --- | --- | --- |
| Output voltage, 20-48 V input, 5 A | 11.997 V | 11.76-12.24 V |
| Output ripple | 7-20 mV p-p | <= 120 mV p-p |
| Load step 5 A -> 2.5 A -> 5 A | +72 mV / -89 mV | within 11.76-12.24 V |
| Phase current sharing | 2.51 A / 2.51 A | - |
| Crossover / phase margin / gain margin | 15.6 kHz / 109 deg / 17.5 dB | stable |

## Model notes

- LTspice has no IRL540N model; an approximate VDMOS model fitted to the datasheet is used. Regulation and transient results are reliable; the simulated efficiency (96-97 %) is optimistic because reverse recovery is not modelled. Expect about 88-92 % in hardware.
- The Bode plot is a calculation, not a measurement. The current-sense gain is read from a datasheet graph. The LTspice load-step response (no ringing) is the cross-check.
- `.raw`, `.op.raw` and `.db` files are LTspice output (hundreds of MB). They are not committed; re-run the `.net` file to regenerate them.
