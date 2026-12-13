# Release v4.2.0

## 新增

- 统一 Python 运行时 `python/detr/`（`infer.py` / `bench.py` / `detr.py`），一条命令切换 8 个模型：
  - **DEIMv2**：N / Pico / Femto / Atto（COCO 80 类，640/640/416/320）
  - **D-FINE**：N / S（COCO 80 类，640）
  - **RF-DETR**：Nano（COCO 91-id，384）
  - 原有 RT-DETR v4.0.1 / v4.1 两个配置保持不变
- 模型清单与启动命令写入 README；`models/README.md` 说明模型放置方式。

## 实测（RK3588，单帧 P50 / 峰值吞吐）

| 模型 | 单帧 | 峰值吞吐 |
|---|---|---|
| DEIMv2-N | 72 ms | 45.7 FPS（12 线程） |
| DEIMv2-Pico | **51 ms** | **69.2 FPS** |
| DEIMv2-Femto | 40 ms | 121.2 FPS（12 线程） |
| DEIMv2-Atto | 25 ms | 155.8 FPS（6 线程） |
| D-FINE-N | 70.5 ms | 41.0 FPS |
| D-FINE-S | 150 ms | 18.8 FPS（12 线程） |
| RF-DETR-Nano | 182 ms | 10.7 FPS（3 线程） |

## 说明

- DEIMv2 / D-FINE / RT-DETR v4.1 均为 "backbone+encoder INT8 + decoder FP16" 拆分部署，
  decoder 保留 FP16 是因为 GridSample 只能跑 GPU。
- 模型文件不入库，需自行导出/编译或从发布附件获取。
- 多线程时每个线程需独立 Detector 实例（rknn 上下文非线程安全）。
