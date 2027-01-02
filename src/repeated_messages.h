// NativeXRenderer - a message that comes again and again is written a few times, then counted (internal).
//
// DiligentCore writes one line for every allocation that fails. When its dynamic heap is full that is one line for
// every draw, without end: a game that hung that way wrote 10 GB of log in nine minutes. The first ones are written as
// they come; after them only the 10th, the 100th, the 1000th and so on, with how many there were.

#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace native_x_renderer {

class RepeatedMessages {
 public:
  static constexpr int kFirst = 5;        // written as they come
  static constexpr int kMostTexts = 256;  // different texts counted; one more is always written

  struct Say {
    bool write = true;
    uint64_t times = 0;  // not 0: it has come this many times, to be said with it
  };

  // One more message of this text. Texts that differ in their numbers alone are one text.
  Say Take(std::string_view text) {
    std::string key;
    key.reserve(text.size());
    for (const char c : text) {
      const bool digit = c >= '0' && c <= '9';
      if (!digit) key.push_back(c);
      else if (key.empty() || key.back() != '#') key.push_back('#');
    }
    std::lock_guard lock(mutex_);
    auto it = counts_.find(key);
    if (it == counts_.end()) {
      if (counts_.size() >= size_t(kMostTexts)) return {};
      it = counts_.emplace(std::move(key), 0).first;
    }
    const uint64_t times = ++it->second;
    if (times <= uint64_t(kFirst)) return {};
    uint64_t power = 10;
    while (power < times && power <= UINT64_MAX / 10) power *= 10;
    return power == times ? Say{true, times} : Say{false, 0};
  }

 private:
  std::mutex mutex_;
  std::unordered_map<std::string, uint64_t> counts_;
};

}  // namespace native_x_renderer
