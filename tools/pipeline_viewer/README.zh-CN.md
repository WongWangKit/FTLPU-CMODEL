# FTLPU Pipeline Viewer

打开 `index.html` 查看 LPU32 的 MEM 对角线转置示例。通过文件选择器可载入 [FIFO 排程](../../docs/traces/sxm-lpu32-fifo.csv) 或其他 CSV。
在仓库目录运行 HTTP 服务时也可以直接打开下方地址。

```text
http://127.0.0.1:8765/tools/pipeline_viewer/?trace=/docs/traces/sxm-lpu32-fifo.csv
```

```csv
start,end,resource,detail
103,135,MXM.E0.Backend,DirectOut BF16 W16/W17
110,111,SXM.E.FifoTranspose,W16/W17 to W2/W3 first output at 142
156,188,MEM.E.Write,slice=0/1 result=72 W2/W3
```

区间为左闭右开，示例记录 SL0 的发射拍。两份排程是同一个输入矩阵的独立示例，见 [整机测试](../../tests/subsystem/sxm/mem_vector_rotate_test.cpp)。
可在仓库根目录用以下命令渲染 SVG，追加 `--window 100:190:Transpose` 可指定局部窗口。

```sh
python scripts/render_schedule_trace.py docs/traces/sxm-lpu32-fifo.csv build/sxm.svg
```
