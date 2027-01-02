// NativeXRenderer - the checks of src/repeated_messages.h. A program of its own, no test library:
//   c++ -std=c++20 -I src tests/repeated_messages_test.cpp -o repeated_messages_test && ./repeated_messages_test
// It ends with 0 when every check holds, and prints the ones that do not.

#include "repeated_messages.h"

#include <cstdio>
#include <string>

namespace {

int failed = 0;

void Check(bool holds, const char* what, int line) {
  if (holds) return;
  std::printf("FAILED line %d: %s\n", line, what);
  ++failed;
}
#define CHECK(x) Check((x), #x, __LINE__)

using native_x_renderer::RepeatedMessages;

}  // namespace

int main() {
  {
    // The first ones are written as they are; after them only the 10th, the 100th, the 1000th, with the count.
    RepeatedMessages messages;
    int written = 0;
    for (int n = 1; n <= 100000; ++n) {
      const RepeatedMessages::Say say = messages.Take("Space in dynamic heap is exhausted!");
      const bool a_power = n == 10 || n == 100 || n == 1000 || n == 10000 || n == 100000;
      CHECK(say.write == (n <= RepeatedMessages::kFirst || a_power));
      CHECK(say.times == (a_power ? uint64_t(n) : 0));
      written += say.write;
    }
    CHECK(written == RepeatedMessages::kFirst + 5);
  }
  {
    // A message whose numbers alone change is the same message; another text is counted on its own.
    RepeatedMessages messages;
    for (int n = 1; n <= RepeatedMessages::kFirst; ++n) {
      CHECK(messages.Take("forced wait time of " + std::to_string(n) + ".5 ms").write);
    }
    CHECK(!messages.Take("forced wait time of 77.1 ms").write);
    const RepeatedMessages::Say other = messages.Take("created new host-visible page");
    CHECK(other.write && other.times == 0);
  }
  {
    // More different texts than it keeps: the ones it has no room for are always written, never lost.
    RepeatedMessages messages;
    for (int n = 0; n < RepeatedMessages::kMostTexts; ++n) messages.Take(std::string("text ") + char('a' + n % 26) + char('a' + n / 26));
    for (int n = 0; n < 50; ++n) {
      const RepeatedMessages::Say say = messages.Take("one text too many");
      CHECK(say.write && say.times == 0);
    }
    // And the ones it keeps are still counted.
    for (int n = 2; n <= RepeatedMessages::kFirst; ++n) CHECK(messages.Take("text aa").write);
    CHECK(!messages.Take("text aa").write);
  }
  if (failed == 0) std::printf("repeated_messages: all checks hold\n");
  return failed == 0 ? 0 : 1;
}
