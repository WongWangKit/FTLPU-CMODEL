#pragma once
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
namespace ftlpu::rtl {
template <class T> class Pipeline {
public:
  explicit Pipeline(std::size_t stages) : delays_(stages ? stages - 1 : 0) {
    if (!stages)
      throw std::invalid_argument("pipeline stages");
  }
  const std::optional<T> &output() const { return output_; }
  const std::optional<T> &tick(std::optional<T> input = {}) {
    // The output is a distinct, stable register. Rotating the preceding
    // delays also advances empty slots, including the first fill and drain.
    occupied_ += input.has_value();
    occupied_ -= output_.has_value();
    if (delays_.empty()) {
      output_ = std::move(input);
    } else {
      output_ = std::move(delays_[next_]);
      delays_[next_] = std::move(input);
      if (++next_ == delays_.size()) next_ = 0;
    }
    return output_;
  }
  void reset() {
    for (auto &s : delays_) s.reset();
    output_.reset();
    next_ = occupied_ = 0;
  }
  bool busy() const { return occupied_ != 0; }

private:
  std::vector<std::optional<T>> delays_;
  std::optional<T> output_;
  std::size_t next_{}, occupied_{};
};
} // namespace ftlpu::rtl
