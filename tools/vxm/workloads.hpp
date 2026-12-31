#pragma once
#include "organization.hpp"

namespace study {
struct Work {
  string name;
  vector<Path> paths;
  bool probe = false;
  bool h3() const { return name.starts_with("SwiGLU-H3"); }
};
// Each explicit path boundary commits a live vector (fanout, precision
// conversion or a new input pair). The planner may introduce further cuts.
inline vector<Work> workloads(unsigned k, bool bf) {
  const Op sum{Add, "@"}, maximum{Max, "@"}, times_x{Mul, "x"};
  const Op mean = scalar(Mul, 1.f / k), eps = scalar(Add, 1e-5f),
           one = scalar(Add, 1.f);
  const Op scale = scalar(Mul, 0.125f);
  return {
      {"Residual", {{"y", "x", {{Add, "z"}}, bf}}},
      {"SiLU", {{"y", "x", {{Neg}, {Exp}, one, {Inv}, times_x}, bf}}},
      {"SwiGLU",
       {{"y", "x", {{Neg}, {Exp}, one, {Inv}, times_x, {Mul, "z"}}, bf}}},
      // Stable H3 with one Newton refinement. Keep +0 and both RNE boundaries.
      {"SwiGLU-H3",
       {{"h", "x", {{Neg}, {Max, "x"}, scalar(Mul, -.5f), {Exp}}},
        {"t", "h", {{Mul, "h"}}},
        {"d", "t", {one}},
        {"r", "d", {{Inv}}},
        {"v", "r", {{Mul, "d"}, {Neg}, scalar(Add, 2.f), {Mul, "r"}}},
        {"n", "x", {{Mul, "t"}, {Max, "x"}, scalar(Add, 0.f)}},
        {"s", "n", {{Mul, "v"}}, true},
        {"y", "s", {{Mul, "z"}}, true}}},
      // tanh approximation expressed via sigmoid.
      {"GELU",
       {{"y",
         "x",
         {times_x,
          times_x,
          scalar(Mul, .044715f),
          {Add, "x"},
          scalar(Mul, -1.59576912f),
          {Exp},
          one,
          {Inv},
          times_x},
         bf}}},
      {"RMSNorm",
       {{"inv", "x", {times_x, sum, mean, eps, {Rsqrt}}},
        {"y", "x", {{Mul, "inv"}, scalar(Mul, 1.125f)}, bf}}},
      {"LayerNorm",
       {{"mu", "x", {sum, mean}},
        {"c", "x", {{Sub, "mu"}}},
        {"inv", "c", {{Mul, "c"}, sum, mean, eps, {Rsqrt}}},
        {"y",
         "c",
         {{Mul, "inv"}, scalar(Mul, 1.125f), scalar(Add, .125f)},
         bf}}},
      {"Softmax",
       {{"max", "x", {scale, maximum}},
        {"e", "x", {scale, {Sub, "max"}, {Exp}}},
        {"inv", "e", {sum, {Inv}}},
        {"y", "e", {{Mul, "inv"}}, bf}}},
      {"LogSoftmax",
       {{"max", "x", {maximum}},
        {"c", "x", {{Sub, "max"}}},
        {"ls", "c", {{Exp}, sum, {Log}}},
        {"y", "c", {{Sub, "ls"}}, bf}}},
      {"RoPE",
       {{"zs", "z", {{Mul, "sin"}}},
        {"xs", "x", {{Mul, "sin"}}},
        {"even", "x", {{Mul, "cos"}, {Sub, "zs"}}, bf},
        {"odd", "z", {{Mul, "cos"}, {Add, "xs"}}, bf}}},
      {"Router",
       {{"max", "x", {maximum}},
        {"e", "x", {{Sub, "max"}, {Exp}}},
        {"inv", "e", {sum, {Inv}}},
        {"y", "e", {{Mul, "inv"}}, bf}}},
      {"Combine", {{"y", "x", {{Mul, "weight"}, sum}, bf}}},
      // Fuse steps 3-5, recomputing t,d in v and t in n. This changes the
      // arithmetic count, so keep it out of the fixed-work aggregate.
      {"SwiGLU-H3-fused",
       {{"h", "x", {{Neg}, {Max, "x"}, scalar(Mul, -.5f), {Exp}}},
        {"r", "h", {{Mul, "h"}, one, {Inv}}},
        {"v",
         "h",
         {{Mul, "h"}, one, {Mul, "r"}, {Neg}, scalar(Add, 2.f), {Mul, "r"}}},
        {"n", "h", {{Mul, "h"}, times_x, {Max, "x"}, scalar(Add, 0.f)}},
        {"s", "n", {{Mul, "v"}}, true},
        {"y", "s", {{Mul, "z"}}, true}},
       true},
      {"MUL_ADD_RCP", {{"y", "p", {{Mul, "weight"}, one, {Inv}}, bf}}, true},
      {"EXP_MUL_ADD", {{"y", "x", {{Exp}, {Mul, "z"}, one}, bf}}, true},
      {"MUL_EXP_ADD", {{"y", "x", {{Mul, "z"}, {Exp}, one}, bf}}, true},
      {"MUL_EXP", {{"y", "x", {{Mul, "z"}, {Exp}}, bf}}, true},
      {"NEG_EXP_ADD_RCP", {{"y", "x", {{Neg}, {Exp}, one, {Inv}}, bf}}, true},
      {"LOG_EXP", {{"y", "p", {{Log}, {Exp}}, bf}}, true}};
}
inline Values inputs(const Work &w, unsigned n, bool bf) {
  Values v;
  unsigned state = 0x78fc2;
  auto randval = [&]() {
    state = 1664525u * state + 1013904223u;
    return (state >> 8) / 16777216.f;
  };
  for (unsigned i = 0; i < n; ++i) {
    float a = randval() * 6 - 3, b = randval() * 2 - 1,
          theta = randval() * 3.14f;
    if (w.h3() && i < 4)
      a = std::array{-110.f, -0.f, 0.f, 80.f}[i];
    for (auto [name, val] :
         std::map<string, float>{{"x", a},
                                 {"z", b},
                                 {"p", .25f + randval()},
                                 {"weight", .125f + .5f * randval()},
                                 {"sin", std::sin(theta)},
                                 {"cos", std::cos(theta)}}) {
      auto &t = v[name];
      t.bf16 = bf;
      t.data.push_back(
          t.bf16 ? vxmath::widen(fp::activation_bf16(bits(val)), Format::Bf16)
                 : bits(val));
    }
  }
  return v;
}
} // namespace study
