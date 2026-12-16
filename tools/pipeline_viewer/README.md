# FTLPU Pipeline Viewer

Open `index.html` to see the LPU32 MEM diagonal schedule. Use the file picker to load the [FIFO schedule](../../docs/traces/sxm-lpu32-fifo.csv) or another CSV.
If the repository is served over HTTP, the link below selects the FIFO example.

```text
http://127.0.0.1:8765/tools/pipeline_viewer/?trace=/docs/traces/sxm-lpu32-fifo.csv
```

```csv
start,end,resource,detail
103,135,MXM.E0.Backend,DirectOut BF16 W16/W17
110,111,SXM.E.FifoTranspose,W16/W17 to W2/W3 first output at 142
156,188,MEM.E.Write,slice=0/1 result=72 W2/W3
```

The examples show half-open SL0 issue intervals for two separate runs of the [system test](../../tests/subsystem/sxm/mem_vector_rotate_test.cpp).
Render SVG from the repository root. Add `--window 100:190:Transpose` to focus on a cycle range.

```sh
python scripts/render_schedule_trace.py docs/traces/sxm-lpu32-fifo.csv build/sxm.svg
```
