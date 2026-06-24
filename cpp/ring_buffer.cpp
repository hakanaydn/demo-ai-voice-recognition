#include "ring_buffer.h"
#include <algorithm>

RingBuffer::RingBuffer(int capacity)
    : m_capacity(capacity)
    , m_buffer(capacity, 0.0f)
    , m_write_pos(0)
    , m_count(0)
{
}

void RingBuffer::write(const float* data, int len)
{
    std::lock_guard<std::mutex> lock(m_mtx);
    for (int i = 0; i < len; ++i) {
        m_buffer[m_write_pos] = data[i];
        m_write_pos = (m_write_pos + 1) % m_capacity;
    }
    m_count = std::min(m_count + len, m_capacity);
}

int RingBuffer::read_last(float* out, int len) const
{
    std::lock_guard<std::mutex> lock(m_mtx);
    int available = std::min(len, m_count);
    if (available <= 0) return 0;

    int start = (m_write_pos - available + m_capacity) % m_capacity;
    for (int i = 0; i < available; ++i) {
        out[i] = m_buffer[(start + i) % m_capacity];
    }
    for (int i = available; i < len; ++i) {
        out[i] = 0.0f;
    }
    return available;
}

int RingBuffer::available() const
{
    std::lock_guard<std::mutex> lock(m_mtx);
    return m_count;
}

void RingBuffer::reset()
{
    std::lock_guard<std::mutex> lock(m_mtx);
    m_write_pos = 0;
    m_count = 0;
    std::fill(m_buffer.begin(), m_buffer.end(), 0.0f);
}
