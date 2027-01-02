"""Insert exact-match, observation-only probes in a scratch copy of CModel."""
from pathlib import Path
import sys


def instrument(root):
    base = Path(root).resolve()
    if any((d / ".git").exists() for d in (base, *base.parents)):
        raise ValueError("use an extracted archive, never the source tree")
    target = base / "include/ftlpu"
    (target / "simbench_log.hpp").write_bytes(Path(__file__).with_name("cycle_log.hpp").read_bytes())

    def change(name, rules):
        path = target / (name + ".hpp")
        text = path.read_text()
        for anchor, code, after in rules:
            if text.count(anchor) != 1:
                raise ValueError(f"expected one match: {name}: {anchor}")
            text = text.replace(anchor, anchor + "\n" + code if after else code + "\n" + anchor)
        path.write_text('#include "ftlpu/simbench_log.hpp"\n' + text)

    # A queue clock can pause or reset. Capture its PC and clock on the
    # global physical edge, only after the actual issue succeeds.
    endpoints = [
        ("c2cs[hemisphere]->tx()", "c2c_tx", "c2c_tx", "stream_index"),
        ("c2cs[hemisphere]->rx()", "c2c_rx", "c2c_rx",
         "stream_index consumer.hemisphere consumer.mem_slice consumer.mem_bank"),
        ("c2c_dmas[hemisphere]->", "c2c_dma", "c2c_dma", "direction ddr4_address vector_count"),
        ("sxms[hemisphere]", "sxm_transpose", "transpose", "opcode shift_distance"),
        ("sxms[hemisphere]", "sxm_permute", "permute", "opcode shift_distance"),
    ]
    def issue_rule(unit, kind, op, names):
        action = unit if unit.endswith("->") else unit + "."
        anchor = f"                {action}issue(*{op});"
        args = ", ".join(f"{op}->{name}" for name in names.split())
        hook = (f'                simbench::endpoint(hemisphere, "{kind}", '
                f'{kind}_queues_[hemisphere], {args});')
        return anchor, hook, True

    change("system/icu", [issue_rule(*e) for e in endpoints])
    change("system/c2c_dma_system", [
        ("        ddr4_.tick();",
         "        simbench::edge(cycle_,chip_.compute_frozen(),chip_.icu().compute_enabled(),chip_.icu().common_barrier_holding(),ddr4_);", True),
    ])
    change("system/tsp_slice_system", [
        ("                auto& fabric = streams_[hemisphere];", "                simbench::side=hemisphere;", True),
        ("        icu_.advance_barrier_events();", "        simbench::observe(mxms_,vxm_,streams_,sxms_);", True),
    ])
    change("mem/mem_array", [
        ("                if (capture_trace_) executed_instructions_.push_back({s, b, tile, op});",
         "                simbench::issue(s,b,tile,op);", False),
    ])
    # Accept both forms of the response enqueue branch. Keep the probe at
    # the same point, before the read/write completion split.
    ddr = (target / "c2c/ddr4.hpp").read_text()
    write_branch = "            if (a.write())"
    push = "                responses_.push_back({cycle_ + registered_delay(r), a.port(), {r.id, r.address}});"
    anchor = write_branch + (" {\n" if write_branch + " {\n" + push in ddr else "\n") + push
    def retirement(name):
        old = f"        {name}_completions_.erase(it);"
        return old if old in ddr else f"        {name}_completions_.pop_back();"

    change("c2c/ddr4", [
        ("        accept_address(transport_lane, false);\n        const auto id = allocate_request_id();",
         "        simbench::ddr(1,cycle_,id,address,transport_lane.value_or(~std::size_t{}));", True),
        ("        accept_address(transport_lane, true);\n        const auto id = allocate_request_id();",
         "        simbench::ddr(2,cycle_,id,address,transport_lane.value_or(~std::size_t{})); simbench::ddr.packet(vector);", True),
        (retirement("read"),
         "        simbench::ddr(3,cycle_,id,completion.address); simbench::ddr.packet(completion.vector);", True),
        (retirement("write"), "        simbench::ddr(4,cycle_,id,completion.address);", True),
        (anchor,
         "            simbench::ddr(5,cycle_,r.id,r.address,a.due,a.write());", False),
        ("            write_completions_.push_back(b.reply);",
         "            simbench::ddr(6,cycle_,b.reply.id,b.reply.address,b.due);", True),
    ])


if __name__ == "__main__":
    instrument(sys.argv[1])
