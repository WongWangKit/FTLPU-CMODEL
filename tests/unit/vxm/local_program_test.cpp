#include "ftlpu/vxm/program.hpp"
#include <stdexcept>

using namespace ftlpu;
int main() {
  auto check = [](bool condition) {
    if (!condition) throw std::runtime_error("NVX3 local stream check failed");
  };
  VxmCommand c;
  auto &r = c.resident;
  r.config.active.fill(true);
  r.count = 2;
  r.interval = 4;
  r.output_each = true;
  r.config.words = {1,6,3,6,4,6,5,7};
  VxmProgram p{{{0,c,false},{200,c,false},{400,c,false}}};
  auto w = encode_vxm_program_image(p);
  check(w.front() == kVxmGroupMagic && (w[2] & kVxmDictionary));
  check(encode_vxm_program_image(decode_vxm_program_image(w).first) == w);
  auto reject = [&](std::vector<std::uint32_t> bad) {
    try { VxmProgramQueue iq; iq.install_image(bad); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("accepted malformed VXM image");
  };
  for (auto magic : {0x3158564eu,0x3258564eu}) {
    auto bad = w;
    bad.front() = magic;
    reject(bad);
    bad = encode_plain_vxm_image(p);
    bad.front() = magic;
    reject(bad);
  }
  auto plain = encode_plain_vxm_image(p);
  plain[5] |= 15;
  reject(plain);
  // The 6144-word limit applies to the encoded store, including calls.
  // A long regular train fits by reusing one local template.
  VxmProgram train;
  for (unsigned i = 0; i < 600; ++i)
    train.runs.push_back({i * 100, c, false});
  check(encode_vxm_program_image(train).size() == 4 + kLocalWords + 3);
  for (unsigned i = 0; i < train.runs.size(); ++i)
    train.runs[i].command.immediate[0] = i;
  bool overflow = false;
  try { (void)encode_vxm_program_image(train); }
  catch (const std::invalid_argument &) { overflow = true; }
  check(overflow);
  plain = encode_plain_vxm_image(p);
  plain.resize(kVxmImageWords + 1);
  reject(plain);
  w.pop_back();
  reject(w);
}
