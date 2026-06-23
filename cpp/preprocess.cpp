#include "preprocess.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>

MFCC::MFCC(int sample_rate, int n_mfcc, int n_fft, int hop_length, int n_mels)
    : m_sample_rate(sample_rate)
    , m_n_mfcc(n_mfcc)
    , m_n_fft(n_fft)
    , m_hop_length(hop_length)
    , m_n_mels(n_mels)
    , m_fft_bins(n_fft / 2 + 1)
{
    build_mel_filterbank();
    build_dct_matrix();
}

static float hz2mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

static float mel2hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

void MFCC::build_mel_filterbank()
{
    m_mel_filterbank.resize(m_n_mels, std::vector<float>(m_fft_bins, 0.0f));

    float low_mel = hz2mel(0);
    float high_mel = hz2mel(m_sample_rate / 2.0f);

    std::vector<float> mel_points(m_n_mels + 2);
    for (int i = 0; i < m_n_mels + 2; ++i) {
        mel_points[i] = low_mel + (high_mel - low_mel) * i / (m_n_mels + 1);
    }

    std::vector<int> fft_bins(m_n_mels + 2);
    for (int i = 0; i < m_n_mels + 2; ++i) {
        float hz = mel2hz(mel_points[i]);
        fft_bins[i] = static_cast<int>(std::floor((m_n_fft + 1) * hz / m_sample_rate));
    }

    for (int m = 1; m <= m_n_mels; ++m) {
        int f_m_minus = fft_bins[m - 1];
        int f_m = fft_bins[m];
        int f_m_plus = fft_bins[m + 1];

        for (int k = f_m_minus; k < f_m; ++k) {
            m_mel_filterbank[m - 1][k] = static_cast<float>(k - f_m_minus)
                                       / static_cast<float>(f_m - f_m_minus);
        }
        for (int k = f_m; k < f_m_plus; ++k) {
            m_mel_filterbank[m - 1][k] = static_cast<float>(f_m_plus - k)
                                       / static_cast<float>(f_m_plus - f_m);
        }
    }
}

void MFCC::build_dct_matrix()
{
    m_dct_matrix.resize(m_n_mfcc, std::vector<float>(m_n_mels, 0.0f));
    for (int i = 0; i < m_n_mfcc; ++i) {
        for (int j = 0; j < m_n_mels; ++j) {
            m_dct_matrix[i][j] = std::cos(M_PI * i * (j + 0.5f) / m_n_mels);
        }
    }
}

std::vector<float> MFCC::frame_signal(const std::vector<float>& signal, int frame_len, int hop_len)
{
    int n_samples = static_cast<int>(signal.size());
    m_n_timesteps = 1 + (n_samples - frame_len) / hop_len;

    std::vector<float> framed(m_n_timesteps * frame_len);
    for (int i = 0; i < m_n_timesteps; ++i) {
        int start = i * hop_len;
        std::copy(signal.begin() + start,
                  signal.begin() + start + frame_len,
                  framed.begin() + i * frame_len);
    }
    return framed;
}

static void rfft(const std::vector<float>& input, std::vector<float>& real, std::vector<float>& imag)
{
    int n = static_cast<int>(input.size());
    real.resize(n);
    imag.resize(n, 0.0f);
    std::copy(input.begin(), input.end(), real.begin());

    // Simple DFT (not optimized but correct for small FFT sizes)
    std::vector<float> out_real(n / 2 + 1, 0.0f);
    std::vector<float> out_imag(n / 2 + 1, 0.0f);

    for (int k = 0; k <= n / 2; ++k) {
        for (int t = 0; t < n; ++t) {
            float angle = -2.0f * M_PI * k * t / n;
            out_real[k] += real[t] * std::cos(angle);
            out_imag[k] += real[t] * std::sin(angle);
        }
    }
    real = out_real;
    imag = out_imag;
}

std::vector<std::vector<float>> MFCC::compute(const std::vector<float>& signal)
{
    // Pre-emphasis
    std::vector<float> emphasized(signal.size());
    emphasized[0] = signal[0];
    for (size_t i = 1; i < signal.size(); ++i) {
        emphasized[i] = signal[i] - 0.97f * signal[i - 1];
    }

    // Frame
    int frame_len = m_n_fft;
    int n_frames = 1 + (static_cast<int>(emphasized.size()) - frame_len) / m_hop_length;
    m_n_timesteps = n_frames;

    // Hamming window
    std::vector<float> window(frame_len);
    for (int i = 0; i < frame_len; ++i) {
        window[i] = 0.54f - 0.46f * std::cos(2.0f * M_PI * i / (frame_len - 1));
    }

    std::vector<std::vector<float>> mfcc_features(n_frames, std::vector<float>(m_n_mfcc, 0.0f));

    for (int f = 0; f < n_frames; ++f) {
        int start = f * m_hop_length;

        // Apply window
        std::vector<float> frame(frame_len);
        for (int i = 0; i < frame_len; ++i) {
            frame[i] = emphasized[start + i] * window[i];
        }

        // FFT
        std::vector<float> real, imag;
        rfft(frame, real, imag);

        // Power spectrum
        std::vector<float> power(m_fft_bins);
        for (int i = 0; i < m_fft_bins; ++i) {
            power[i] = real[i] * real[i] + imag[i] * imag[i];
        }

        // Mel filterbank
        std::vector<float> mel_energy(m_n_mels, 0.0f);
        for (int m = 0; m < m_n_mels; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < m_fft_bins; ++k) {
                sum += power[k] * m_mel_filterbank[m][k];
            }
            mel_energy[m] = sum;
        }

        // Log
        for (int m = 0; m < m_n_mels; ++m) {
            if (mel_energy[m] < 1e-10f) mel_energy[m] = 1e-10f;
            mel_energy[m] = std::log(mel_energy[m]);
        }

        // DCT
        for (int i = 0; i < m_n_mfcc; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < m_n_mels; ++j) {
                sum += mel_energy[j] * m_dct_matrix[i][j];
            }
            mfcc_features[f][i] = sum;
        }
    }

    return mfcc_features;
}
