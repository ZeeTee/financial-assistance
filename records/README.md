# 回测记录

每次正式回测把 `scripts/export_run.py` 的产物放在这里，便于长期对比与复盘。
数据本身（SQLite）不入库；这里只存**结果文件**。

```bash
.venv/bin/python -m sequoia_x.backtest.run --start 2023-12-01 --end 2026-12-08 \
    --initial-cash 100000 --name v1_3y
.venv/bin/python scripts/export_run.py --run-id <id> --out records/v1_3y
```

每个目录包含：

| 文件 | 内容 |
|---|---|
| `summary.md` | 参数、指标、分月、归因、最好/最差交易 |
| `trades.csv` | 每一笔成交（含分批止盈的多条腿） |
| `equity.csv` | 每日权益、现金、持仓市值、仓位、基准、回撤 |
| `monthly.csv` | 分月收益 |
| `attribution.csv` | 策略 / 行业归因 |
| `meta.json` | 运行参数与数据口径 |

约定：
- 目录名 = 回测运行名（`bt_run.name`），如 `v1_3y`；
- 每次改参数/信号都新建目录，不覆盖历史；
- 结论写进 `docs/strategy-v2.md` 或 `summary.md`，不要只留在聊天里。
