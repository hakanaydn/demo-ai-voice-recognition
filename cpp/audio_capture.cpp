#include "audio_capture.h"
#include <iostream>

AudioCapture::AudioCapture(int sample_rate, int channels, int frame_size)
    : m_handle(nullptr)
    , m_sample_rate(sample_rate)
    , m_channels(channels)
    , m_frame_size(frame_size)
{
}

AudioCapture::~AudioCapture()
{
    close();
}

bool AudioCapture::open(const std::string& device)
{
    int err;
    err = snd_pcm_open(&m_handle, device.c_str(), SND_PCM_STREAM_CAPTURE, 0);
    if (err < 0) {
        std::cerr << "ALSA open error (" << device << "): "
                  << snd_strerror(err) << std::endl;
        return false;
    }

    snd_pcm_hw_params_t* hw_params;
    snd_pcm_hw_params_alloca(&hw_params);
    snd_pcm_hw_params_any(m_handle, hw_params);
    snd_pcm_hw_params_set_access(m_handle, hw_params,
                                 SND_PCM_ACCESS_RW_INTERLEAVED);
    snd_pcm_hw_params_set_format(m_handle, hw_params, SND_PCM_FORMAT_S16_LE);
    snd_pcm_hw_params_set_channels(m_handle, hw_params, m_channels);

    unsigned int rate = static_cast<unsigned int>(m_sample_rate);
    snd_pcm_hw_params_set_rate_near(m_handle, hw_params, &rate, nullptr);
    m_sample_rate = static_cast<int>(rate);

    snd_pcm_uframes_t buffer_frames = static_cast<snd_pcm_uframes_t>(m_frame_size);
    snd_pcm_hw_params_set_buffer_size_near(m_handle, hw_params, &buffer_frames);

    unsigned int periods = 4;
    snd_pcm_hw_params_set_periods_near(m_handle, hw_params, &periods, nullptr);

    err = snd_pcm_hw_params(m_handle, hw_params);
    if (err < 0) {
        std::cerr << "ALSA hw_params error: " << snd_strerror(err) << std::endl;
        close();
        return false;
    }

    snd_pcm_sw_params_t* sw_params;
    snd_pcm_sw_params_alloca(&sw_params);
    snd_pcm_sw_params_current(m_handle, sw_params);
    snd_pcm_sw_params_set_start_threshold(m_handle, sw_params, 0);
    snd_pcm_sw_params(m_handle, sw_params);

    snd_pcm_prepare(m_handle);

    unsigned int actual_rate = 0;
    snd_pcm_hw_params_get_rate(hw_params, &actual_rate, nullptr);
    std::cout << "Mikrofon acildi: " << device
              << " @" << actual_rate << " Hz" << std::endl;

    return true;
}

bool AudioCapture::read(std::vector<float>& buffer)
{
    if (!m_handle) return false;

    buffer.resize(m_frame_size);
    std::vector<int16_t> raw(m_frame_size);

    int err = snd_pcm_readi(m_handle, raw.data(), m_frame_size);
    if (err == -EPIPE) {
        snd_pcm_prepare(m_handle);
        err = snd_pcm_readi(m_handle, raw.data(), m_frame_size);
    }
    if (err < 0) {
        std::cerr << "ALSA read error: " << snd_strerror(err) << std::endl;
        return false;
    }

    for (int i = 0; i < m_frame_size; ++i) {
        buffer[i] = static_cast<float>(raw[i]) / 32768.0f;
    }
    return true;
}

void AudioCapture::close()
{
    if (m_handle) {
        snd_pcm_drain(m_handle);
        snd_pcm_close(m_handle);
        m_handle = nullptr;
    }
}
