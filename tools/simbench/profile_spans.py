"""Add passive exponent counters to an isolated scratch copy of CModel.

Build and run this copy separately, never use it in speed ratios. Redirect
stderr to a file. One histogram is emitted by each host thread on exit.
Categories are partial banks, invalid/wide weights, non-compact weights,
non-finite activation, unsafe scale, then other fallback operands.
"""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("extracted_source", type=Path)
args = parser.parse_args()
root = args.extracted_source.resolve()
if (root/'.git').exists():
    parser.error("use a disposable extracted source directory")
f = root / "include/ftlpu/mxm/packet_cell.hpp"
s=f.read_text()
s='#include <cstdio>\n'+s
needle="      compute_aligned(a,d,bits);"
if s.count(needle)!=1 or "SPREAD %d" in s:
    raise ValueError("expected one unmodified fallback")
s=s.replace(needle,r"""      struct Profile {
          unsigned long long hist[6][257]{};
          ~Profile() {
            for(int k=0;k<6;++k)
              for(int i=0;i<=256;++i)
                if(hist[k][i]) std::fprintf(stderr, "SPREAD %d %d %llu\n",k,i,hist[k][i]);
          }
      };
      static thread_local Profile profile;
      unsigned high=0,low=255;
      for (auto val:a.words) { unsigned e=(val>>7)&255; high=std::max(high,e); if(e) low=std::min(low,e); }
      const auto span=high ? high-low:0;
      ++profile.hist[(count<16)?0:!decoded.base?1:!decoded.compact?2:high==255?3:
          (int(low)+decoded.base-268 < -126 || int(low)+decoded.base-268>64)?4:5][span];
"""+needle)
f.write_text(s)
