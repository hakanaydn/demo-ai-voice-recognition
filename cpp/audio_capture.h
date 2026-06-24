#ifndef AUDIO_CAPTURE_H
#define AUDIO_CAPTURE_H

#include <alsa/asoundlib.h>
#include <string>
#include <vector>

class AudioCapture {
public:
    AudioCapture(int sample_rate = 16000, int channels = 1,
                 int frame_size = 16000);
    ~AudioCapture();

    bool open(const std::string& device = "default");
    bool read(std::vector<float>& buffer);
    void close();

    bool open_playback(const std::string& device = "default");
    bool write(const std::vector<float>& buffer);
    void close_playback();

    bool is_open() const { return m_handle != nullptr; }
    int sample_rate() const { return m_sample_rate; }
    int frame_size() const { return m_frame_size; }

private:
    snd_pcm_t* m_handle;
    snd_pcm_t* m_play_handle;
    int m_sample_rate;
    int m_channels;
    int m_frame_size;
};

#endif
