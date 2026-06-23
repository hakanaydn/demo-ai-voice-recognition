#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <vector>

class MFCC {
public:
    MFCC(int sample_rate = 16000, int n_mfcc = 13,
         int n_fft = 512, int hop_length = 160, int n_mels = 40);

    std::vector<std::vector<float>> compute(const std::vector<float>& signal);
    int n_timesteps() const { return m_n_timesteps; }
    int n_coeffs() const { return m_n_mfcc; }

private:
    void build_mel_filterbank();
    void build_dct_matrix();
    std::vector<float> frame_signal(const std::vector<float>& signal, int frame_len, int hop_len);

    int m_sample_rate;
    int m_n_mfcc;
    int m_n_fft;
    int m_hop_length;
    int m_n_mels;
    int m_n_timesteps;
    int m_fft_bins;

    std::vector<std::vector<float>> m_mel_filterbank;
    std::vector<std::vector<float>> m_dct_matrix;
};

#endif
