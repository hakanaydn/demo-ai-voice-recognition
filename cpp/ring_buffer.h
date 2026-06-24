#ifndef RING_BUFFER_H
#define RING_BUFFER_H

#include <vector>
#include <mutex>

class RingBuffer {
public:
    RingBuffer(int capacity);

    void write(const float* data, int len);
    int read_last(float* out, int len) const;
    int available() const;
    int capacity() const { return m_capacity; }
    void reset();

private:
    int m_capacity;
    std::vector<float> m_buffer;
    int m_write_pos;
    int m_count;
    mutable std::mutex m_mtx;
};

#endif
