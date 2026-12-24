#ifndef PARALLEL_TEXT_H
#define PARALLEL_TEXT_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

namespace ModuleIO
{

/// Append a number as a stream with std::scientific and this precision prints it.
inline void append_number(std::string& text, const double value, const int precision)
{
    char buffer[64];
    const int length = std::snprintf(buffer, sizeof(buffer), "%.*e", precision, value);
    text.append(buffer, std::min<std::size_t>(length, sizeof(buffer) - 1));
}

template <typename T>
void append_number(std::string& text, const std::complex<T>& value, const int precision)
{
    text += '(';
    append_number(text, static_cast<double>(value.real()), precision);
    text += ',';
    append_number(text, static_cast<double>(value.imag()), precision);
    text += ')';
}

/// Write the text of the items 0 to count - 1 in order. append(i, text) adds
/// the text of item i. The items are formatted in parallel.
template <typename Append>
void write_text(std::ostream& os, const std::size_t count, const Append& append)
{
    const std::size_t chunk = 512;
    const std::size_t batch = 1024;
    std::vector<std::string> texts(std::min(batch, (count + chunk - 1) / chunk));
    for (std::size_t first = 0; first < count; first += batch * chunk)
    {
        const int used = static_cast<int>(std::min(texts.size(), (count - first + chunk - 1) / chunk));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < used; ++i)
        {
            texts[i].clear();
            const std::size_t begin = first + i * chunk;
            const std::size_t end = std::min(count, begin + chunk);
            for (std::size_t item = begin; item < end; ++item)
            {
                append(item, texts[i]);
            }
        }
        for (int i = 0; i < used; ++i)
        {
            os.write(texts[i].data(), texts[i].size());
        }
    }
}

/// Read data.size() finite numbers separated by white space. The text is
/// converted in parallel. Returns false if the numbers end too early.
inline bool read_numbers(std::istream& is, std::vector<double>& data)
{
    const std::size_t chunk = 65536;
    const std::size_t batch = 256;
    const auto is_space = [](const char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    std::string text;
    std::size_t done = 0;
    while (done < data.size())
    {
        text.resize(batch * chunk);
        is.read(&text[0], text.size());
        text.resize(is.gcount());
        if (text.empty())
        {
            return false;
        }
        // Complete the last number of this block.
        for (char c = text.back(); !is_space(c) && is.get(c);)
        {
            text += c;
        }

        const int used = static_cast<int>((text.size() + chunk - 1) / chunk);
        std::vector<std::vector<double>> values(used);
        std::vector<char> complete(used, 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < used; ++i)
        {
            // A number belongs to the chunk that holds its first character.
            const char* const end = text.data() + std::min(text.size(), (i + 1) * chunk);
            const char* position = text.data() + i * chunk;
            while (i > 0 && position < end && !is_space(position[-1]))
            {
                ++position;
            }
            while (true)
            {
                while (position < end && is_space(*position))
                {
                    ++position;
                }
                if (position >= end)
                {
                    break;
                }
                char* next = nullptr;
                const double value = std::strtod(position, &next);
                if (next == position || !std::isfinite(value))
                {
                    complete[i] = 0;
                    break;
                }
                values[i].push_back(value);
                position = next;
            }
        }
        for (int i = 0; i < used && done < data.size(); ++i)
        {
            const std::size_t count = std::min(values[i].size(), data.size() - done);
            std::copy_n(values[i].begin(), count, data.begin() + done);
            done += count;
            if (!complete[i] && done < data.size())
            {
                return false;
            }
        }
    }
    return true;
}

} // namespace ModuleIO

#endif // PARALLEL_TEXT_H
