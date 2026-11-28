"""Analyse ONE sustained note (not chords or an entire film score).

Install: python3 -m pip install numpy scipy matplotlib librosa soundfile
Run: python3 clean_note_analysis.py "path/to/note.wav"
Optional: --start 0.1 --duration 1.0 --expected A4
Expected note is a comparison only: it never changes the detected pitch.
No filename? A file chooser opens. Original recordings are never modified.
"""
from pathlib import Path
import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


def spectrum(y, sr):
    """One-sided amplitude spectrum. N is ORIGINAL length, not FFT output length."""
    n = len(y)
    window = np.hanning(n)
    transform = np.fft.rfft((y - np.mean(y)) * window)
    frequencies = np.fft.rfftfreq(n, d=1.0 / sr)
    amplitudes = np.abs(transform) / window.sum()
    # Double AMPLITUDES to combine positive/negative frequency contributions.
    # Do not double frequencies. DC and (for even N) Nyquist are unpaired.
    amplitudes[1:-1 if n % 2 == 0 else None] *= 2
    return frequencies, amplitudes


def pitch_track(y, sr):
    # Enough samples for at least two periods at 65 Hz.
    frame = 2 ** int(np.ceil(np.log2(max(2048, 2 * sr / 65))))
    if len(y) < frame:
        raise ValueError('Choose a longer segment for pitch estimation.')
    hop = frame // 4
    f0, voiced, probability = librosa.pyin(
        y, sr=sr, fmin=65, fmax=min(2000, sr / 2 - 1),
        frame_length=frame, hop_length=hop, center=False)
    frames = librosa.util.frame(y, frame_length=frame, hop_length=hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    # Relative -40 dB energy gate excludes a quiet tail; pYIN also rejects
    # frames it considers unvoiced. Neither guarantees freedom from octave errors.
    valid = voiced & np.isfinite(f0) & (rms > rms.max() * 0.01)
    times = (np.arange(len(f0)) * hop + frame / 2) / sr
    return times, np.where(valid, f0, np.nan), probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?')
    parser.add_argument('--start', type=float, default=0.1)
    parser.add_argument('--duration', type=float, default=1.0)
    parser.add_argument('--expected', help='Optional reference, e.g. A4 or C4')
    args = parser.parse_args()
    if not args.file:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        args.file = filedialog.askopenfilename(title='Choose a single-note recording')
        root.destroy()
        if not args.file:
            return
    if args.start < 0 or args.duration <= 0:
        parser.error('Start must be nonnegative; duration must be positive.')
    path = Path(args.file).expanduser().resolve()
    # Preserve the sample rate stored in the file. Never relabel it manually.
    y, sr = librosa.load(path, sr=None, mono=True)
    segment = y[int(args.start * sr):int((args.start + args.duration) * sr)]
    if len(segment) < 3 or not np.any(segment):
        parser.error('Selected segment is empty or silent; change --start/--duration.')
    freqs, amps = spectrum(segment, sr)
    times, f0, probability = pitch_track(segment, sr)
    peaks, _ = find_peaks(amps)
    peaks = peaks[(freqs[peaks] >= 65) & (freqs[peaks] <= 5000)]
    peaks = peaks[np.argsort(amps[peaks])[::-1]][:8]
    print(f'File: {path.name}\nSample rate: {sr} Hz')
    print(f'File duration: {len(y)/sr:.3f} s; analysed: {len(segment)/sr:.3f} s')
    print(f'FFT bin spacing = sr/N = {sr/len(segment):.3f} Hz')
    print('Strongest spectral peaks (not necessarily fundamentals):')
    for k in peaks:
        print(f'  {freqs[k]:9.2f} Hz   amplitude {amps[k]:.5f}')
    if np.any(np.isfinite(f0)):
        estimate = float(np.nanmedian(f0))
        print(f'Estimated fundamental: {estimate:.2f} Hz ({librosa.hz_to_note(estimate)})')
        print(f'Accepted pitch frames: {np.isfinite(f0).sum()}/{len(f0)}')
        print('Pitch is an estimate: inspect the spectrum for octave ambiguity.')
        if args.expected:
            reference = float(librosa.note_to_hz(args.expected))
            print(f'Reference {args.expected}: {reference:.2f} Hz; '
                  f'difference {1200*np.log2(estimate/reference):+.1f} cents')
    else:
        print('No reliable pitch frames. Choose a sustained, audible segment.')
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), constrained_layout=True)
    axes[0].plot(np.arange(len(y))/sr, y, linewidth=0.5)
    axes[0].axvspan(args.start, args.start + len(segment)/sr, alpha=0.2, color='orange')
    axes[0].set(title=path.name, xlabel='Time (s)', ylabel='Amplitude')
    axes[1].plot(freqs, amps)
    axes[1].set(xlim=(0, min(5000, sr/2)), xlabel='Frequency (Hz)',
                ylabel='Amplitude', title='Windowed one-sided FFT of selected segment')
    if args.expected:
        axes[1].axvline(librosa.note_to_hz(args.expected), color='orange',
                       linestyle='--', label='Expected fundamental (reference only)')
        axes[1].legend()
    axes[2].plot(times + args.start, f0, '.')
    axes[2].set(xlabel='Time (s)', ylabel='Estimated f0 (Hz)', title='pYIN pitch estimates')
    n_fft, hop = 4096, 512
    db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)), ref=np.max)
    im = librosa.display.specshow(db, sr=sr, hop_length=hop, x_axis='time',
                                  y_axis='linear', ax=axes[3])
    axes[3].set(ylim=(0, min(5000, sr/2)), title='Spectrogram', ylabel='Frequency (Hz)')
    fig.colorbar(im, ax=axes[3], format='%+2.0f dB')
    plt.show()


if __name__ == '__main__':
    main()
