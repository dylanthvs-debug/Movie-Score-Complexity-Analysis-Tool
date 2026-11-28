"""Inspect one recorded musical note using waveforms, an FFT, and a spectrogram."""

from pathlib import Path
import re
import shlex

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def choose_recording():
    while True:
        entry = input("Recording path (drag a file here, or press Enter to browse): ").strip()
        if entry:
            path = Path(entry).expanduser()
            if path.is_file():
                return path

            # macOS Terminal can insert a shell-escaped path when a file is dropped.
            try:
                parts = shlex.split(entry)
            except ValueError:
                parts = []
            if len(parts) == 1:
                path = Path(parts[0]).expanduser()
                if path.is_file():
                    return path
            print("File not found. Try the recording path again.")
            continue

        try:
            import tkinter as tk
            from tkinter.filedialog import askopenfilename

            root = tk.Tk()
            root.withdraw()
            try:
                filename = askopenfilename(title="Choose a recording")
            finally:
                root.destroy()
        except (ImportError, RuntimeError) as error:
            print(f"File browser unavailable ({error}). Paste or drag in the path.")
            continue
        except tk.TclError as error:
            print(f"File browser unavailable ({error}). Paste or drag in the path.")
            continue

        if filename:
            return Path(filename)
        return None


def ask_note():
    while True:
        note = input("Recorded note (e.g. A4, C#4, Bb3; middle C is C4): ").strip()
        if re.fullmatch(r"[A-Ga-g][#b♯♭]?-?\d", note):
            return note[0].upper() + note[1:]
        print("Enter a note name with its octave, such as A4.")


def analyze_recording(path, note):
    try:
        audio, sample_rate = librosa.load(path, sr=None)
    except (OSError, EOFError, RuntimeError) as error:
        print(f"Could not read {path.name}: {error}")
        return
    if audio.size < 2:
        print("Recording is too short to analyze.")
        return

    duration = audio.size / sample_rate
    segment = audio[:max(2, int(0.4 * sample_rate))]
    fft_duration = segment.size / sample_rate
    bin_spacing = sample_rate / segment.size
    frequencies = np.fft.rfftfreq(segment.size, d=1 / sample_rate)
    magnitudes = np.abs(np.fft.rfft(segment))

    expected = float(librosa.note_to_hz(note))
    strongest_index = 1 + int(np.argmax(magnitudes[1:]))
    strongest = frequencies[strongest_index] if magnitudes[strongest_index] > 0 else None

    print(f"\n{path.name} | {note} | {sample_rate:,} Hz sample rate | {duration:.3f} s")
    print(f"FFT window 0–{fft_duration:.3f} s | Bin spacing {bin_spacing:.2f} Hz")
    if strongest is None:
        print("Strongest FFT peak unavailable (no non-DC energy in the FFT window).")
    else:
        print(f"Strongest FFT peak {strongest:.2f} Hz | {strongest / expected:.3f}× expected")

    reference_bins = []
    for label, target in (("Expected fundamental", expected), ("Second harmonic", 2 * expected)):
        if not frequencies[1] / 2 <= target <= frequencies[-1]:
            print(f"{label} {target:.2f} Hz | Outside usable FFT bins")
            reference_bins.append(None)
            continue
        index = 1 + int(np.argmin(np.abs(frequencies[1:] - target)))
        print(f"{label} {target:.2f} Hz | Bin {frequencies[index]:.2f} Hz "
              f"| Magnitude {magnitudes[index]:.4g}")
        reference_bins.append(index)

    fundamental_bin, harmonic_bin = reference_bins
    if (fundamental_bin is not None and harmonic_bin is not None
            and fundamental_bin != harmonic_bin and magnitudes[fundamental_bin] > 0):
        print(f"Second harmonic / fundamental magnitude "
              f"{magnitudes[harmonic_bin] / magnitudes[fundamental_bin]:.3g}×")

    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    figure.suptitle(f"{note} — {path.name}")
    full, first_second, spectrum, spectrogram = axes.flat

    librosa.display.waveshow(audio, sr=sample_rate, ax=full)
    full.set(title="Full waveform", xlabel="Time (s)", ylabel="Amplitude")

    excerpt = audio[:sample_rate]
    librosa.display.waveshow(excerpt, sr=sample_rate, ax=first_second)
    first_second.set(title="First second of recording", xlabel="Time (s)", ylabel="Amplitude")

    upper_limit = min(sample_rate / 2, max(2000, 2.2 * expected, 1.1 * (strongest or 0)))
    spectrum.plot(frequencies, magnitudes, color="tab:blue")
    for label, target, color in (
        ("Expected fundamental", expected, "tab:green"),
        ("Second harmonic", 2 * expected, "tab:orange"),
        ("Strongest FFT peak", strongest, "tab:purple"),
    ):
        if target is not None and target <= upper_limit:
            spectrum.axvline(target, color=color, linestyle="--", label=label)
    if spectrum.get_legend_handles_labels()[0]:
        spectrum.legend(fontsize="small")
    spectrum.set(title=f"FFT spectrum (0–{fft_duration:.3f} s)",
                 xlabel="Frequency (Hz)", ylabel="FFT magnitude", xlim=(0, upper_limit))

    n_fft = min(2048, 2 ** (audio.size.bit_length() - 1))
    hop_length = n_fft // 4 or 1
    stft = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    decibels = librosa.amplitude_to_db(stft, ref=np.max) if stft.any() else np.full_like(stft, -80)
    mesh = librosa.display.specshow(
        decibels, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, x_axis="time",
        y_axis="linear", ax=spectrogram, vmin=-80, vmax=0,
    )
    spectrogram.set(title="Spectrogram", xlabel="Time (s)", ylabel="Frequency (Hz)",
                    ylim=(0, upper_limit))
    figure.colorbar(mesh, ax=spectrogram, label="dB relative to maximum")
    plt.show()


def main():
    try:
        while (path := choose_recording()) is not None:
            note = ask_note()
            try:
                analyze_recording(path, note)
            finally:
                plt.close("all")
            if input("\nAnalyze another recording? [y/N] ").strip().lower() not in {"y", "yes"}:
                break
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
