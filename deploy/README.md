# 部署：每交易日 01:00 自动出策略

## 方案 A：systemd（推荐，关机错过的会补跑）

```bash
sudo cp deploy/nightly.service deploy/nightly.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nightly.timer
systemctl list-timers nightly.timer     # 确认下次触发时间
journalctl -u nightly.service -n 50    # 看最近一次输出
```

`Persistent=true` 会在机器关机/休眠错过 01:00 后，开机补跑一次。

## 方案 B：cron

```cron
# 每天 01:00 触发，脚本内部用交易日历判断，非交易日直接退出
0 1 * * *  /root/Financial-assistant/Sequoia-X/scripts/nightly.sh >> /root/Financial-assistant/Sequoia-X/log/cron.log 2>&1
```

不要写成 `1 1 * * 1-5`：A 股有节假日与调休，周一到周五不等于交易日。

## 看板

```bash
cd /root/Financial-assistant/Sequoia-X
.venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787
# 浏览器打开 http://127.0.0.1:8787
```

需要对外访问时，用 nginx 反代并加 Basic Auth，**不要直接把 8787 暴露到公网**
（里面有你的持仓与推荐记录）。

## 时间线（每交易日）

```
01:00  nightly.sh 启动
01:00  daily.py：交易日判断 → 增量拉日线（新浪，约 3000 只 × 0.3s）
01:20  生成 T 日策略 → data/plans/YYYY-MM-DD.json + data/reports/YYYY-MM-DD.md
01:21  写台账 rec + 结算 5/10/20 日 → 飞书推送
01:22  滚动回测（3 个月窗口）→ bt_* 表
01:30  看板自动反映新数据（无需重启）
```

## 排障

- `data/sequoia_v2.db` 1.6 GB 属正常（1252 万根日线，全历史后复权）。
- 新浪接口按 IP 限流：`sync_bars_sina` 已串行 + 0.2s 间隔，连续失败 5 次会退避 60s。
- baostock 已因并发拉取被拉黑（错误 10001011），不要再把回填切回 baostock 多进程。

## 接入「在线工具箱」（/root/dshworkspace/aggregation-page）

看板已作为工具 `sequoia-x` 挂到工具箱：首页出现「📈 A 股持股推荐」，点进去是
`/tools/sequoia-x/` 入口页（显示最新回测 KPI 与今日策略摘要），再点「打开完整看板」
进入 `/tools/sequoia-x/app/`（完整 6 页看板）。

实现方式：工具箱 Node 服务加了一条流式反向代理
`/tools/sequoia-x/app/* → http://127.0.0.1:8787/*`，于是看板与门户**同源**，
CSP/Cookie/相对路径都成立，8787 不需要暴露到公网。

安装（幂等，可重复执行；改前会备份为 `*.bak.sequoia`）：

```bash
sudo python3 /root/Financial-assistant/Sequoia-X/integrations/toolbox/install.py
sudo systemctl restart aggregation-page
```

看板进程用 pm2 常驻（与 dsh 同一个 pm2）：

```bash
pm2 start .venv/bin/uvicorn --name sequoia-dashboard --interpreter none -- \
    sequoia_x.web.app:app --host 127.0.0.1 --port 8787
pm2 save
```

或者用 systemd（二者选一，别同时开）：

```bash
sudo cp deploy/sequoia-dashboard.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now sequoia-dashboard
```

验证：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/tools/sequoia-x/
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/tools/sequoia-x/app/
curl -s -o /dev/null -w '%{http_code}\n' https://www.zeetng.cloud/tools/sequoia-x/app/
```

看板没起时，`/tools/sequoia-x/app/` 会返回 502 页面并直接打印启动命令，不会白屏。
