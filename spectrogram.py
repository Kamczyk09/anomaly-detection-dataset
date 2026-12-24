import numpy as np
from scipy.signal import spectrogram

# The spectrogram of the published WASD images, reproduced to the rounding of their uint16 values
# (checked on recordings that we hold both as IQ and as a WASD image):
#   time:      window 4096, hop 810 -> 1600 frames         -> mean amplitude of 4 -> 400 x 52.7 us
#   frequency: 4096 bins of 15 kHz  -> central 3200 (48 MHz) -> maximum of 8      -> 400 x 120 kHz
WINDOW = "blackmanharris"
NFFT = 4096
HOP = 810
FREQ_BINS_KEPT = 3200    # the middle 48 MHz; the edges are guard bands
FREQ_BLOCK = 8
TIME_FRAMES_KEPT = 1600
TIME_BLOCK = 4
SIDE = 400

WASD_LEVEL_DB = 58.095          # from dB of the IQ samples to WASD image values, with level_offset_db
COUNTS_PER_DB = 65535 / 195     # uint16 images: the full range is 195 dB


def power_map(iq, fs):
    """Spectrogram in linear power, shape (400 time, 400 frequency), and its duration in ms.

    A steady tone of power P gives about P in its pixel.
    """
    # detrend=False: scipy's default removes the mean of every window, which would also delete
    # any real signal sitting exactly at 0 Hz
    f, t, amplitude = spectrogram(iq, fs=fs, window=WINDOW, nperseg=NFFT, noverlap=NFFT - HOP,
                                  detrend=False, return_onesided=False, scaling="spectrum",
                                  mode="magnitude")
    amplitude = np.fft.fftshift(amplitude, axes=0)

    # Keep only the middle 48 MHz
    center = NFFT // 2
    amplitude = amplitude[center - FREQ_BINS_KEPT // 2: center + FREQ_BINS_KEPT // 2,
                          :TIME_FRAMES_KEPT]

    amplitude = amplitude.reshape(FREQ_BINS_KEPT, SIDE, TIME_BLOCK).mean(axis=2)
    amplitude = amplitude.reshape(SIDE, FREQ_BLOCK, SIDE).max(axis=1)
    return amplitude.T ** 2, t[TIME_FRAMES_KEPT - 1] * 1e3  # (time, frequency)


def iq_to_spectrogram(iq, fs, level_offset_db=0.0):
    """The same spectrogram in dB, on the scale of the WASD images.

    level_offset_db: calibration of the receiver, iq_level_offset in the metadata of a recording.
    """
    power, duration_ms = power_map(iq, fs)
    return 10 * np.log10(power) + level_offset_db + WASD_LEVEL_DB, duration_ms


def db_to_stored(image_db, dtype):
    """Image in dB as it is stored: uint16 counts like WASD, or dB in a float type."""
    if np.dtype(dtype) == np.uint16:
        return np.clip(np.round(image_db * COUNTS_PER_DB), 0, 65535).astype(np.uint16)
    return image_db.astype(dtype)


def stored_to_db(image):
    """The reverse of db_to_stored, as float32."""
    image = np.asarray(image)
    if image.dtype == np.uint16:
        return image.astype(np.float32) / COUNTS_PER_DB
    return image.astype(np.float32)
