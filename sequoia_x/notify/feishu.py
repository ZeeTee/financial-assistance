"""飞书通知模块：将选股结果通过 Webhook 推送至飞书群。"""

import json
from datetime import date

import requests

from sequoia_x.core.config import Settings
from sequoia_x.core.logger import get_logger

logger = get_logger(__name__)


class FeishuNotifier:
    """飞书 Webhook 推送器。

    根据策略的 webhook_key 路由到对应的飞书机器人。
    若 webhook_key 未在 Settings.strategy_webhooks 中配置，
    则 fallback 到 Settings.feishu_webhook_url。
    """

    def __init__(self, settings: Settings) -> None:
        """
        初始化 FeishuNotifier。

        Args:
            settings: Settings 实例，提供 Webhook URL 配置。
        """
        self.settings = settings

    @staticmethod
    def _to_xueqiu_code(code: str) -> str:
        """将纯数字代码转为雪球格式：6开头→SH，4/8开头→BJ，其余→SZ。"""
        if code.startswith("6"):
            return f"SH{code}"
        elif code.startswith(("4", "8")):
            return f"BJ{code}"
        return f"SZ{code}"

    @staticmethod
    def _get_stock_names(symbols: list[str]) -> dict[str, str]:
        """通过 baostock 批量查询股票名称，返回 {code: name} 映射。"""
        import baostock as bs
        bs.login()
        mapping = {}
        for code in symbols:
            prefix = "sh" if code.startswith(("6", "9")) else "sz"
            rs = bs.query_stock_basic(code=f"{prefix}.{code}")
            while rs.next():
                row = rs.get_row_data()
                mapping[code] = row[1]  # 第2个字段是股票名称
        bs.logout()
        return mapping

    def _build_card(self, symbols: list[str], strategy_name: str) -> dict:
        today = date.today().strftime("%Y-%m-%d")
        names = self._get_stock_names(symbols)

        links: list[str] = []
        for code in symbols:
            xq_code = self._to_xueqiu_code(code)
            name = names.get(code, xq_code)
            links.append(f"[{name}](https://xueqiu.com/S/{xq_code})")

        symbol_text = " ".join(links) if links else "（无选股结果）"

        return {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {
                        "tag": "plain_text",
                        "content": f"📈 Sequoia-X 选股播报 | {strategy_name}",
                    },
                    "template": "blue",
                },
                "elements": [
                    {
                        "tag": "div",
                        "text": {
                            "tag": "lark_md",
                            "content": f"**日期：** {today}\n**策略：** {strategy_name}\n**选股数量：** {len(symbols)}",
                        },
                    },
                    {"tag": "hr"},
                    {
                        "tag": "div",
                        "text": {
                            "tag": "lark_md",
                            "content": f"**选股列表：**\n{symbol_text}",
                        },
                    },
                ],
            },
        }

    def send(
        self,
        symbols: list[str],
        strategy_name: str,
        webhook_key: str = "default",
    ) -> None:
        """
        将选股结果格式化为飞书卡片消息并 POST 至对应 Webhook。

        根据 webhook_key 从 Settings 中查找专属 URL；
        若未配置，则 fallback 到 feishu_webhook_url。

        Args:
            symbols: 选股结果代码列表。
            strategy_name: 策略名称，用于卡片标题。
            webhook_key: 策略标识，用于路由到对应飞书机器人。

        Raises:
            不抛出异常，HTTP 失败时记录 ERROR 日志。
        """
        url = self.settings.get_webhook_url(webhook_key)
        payload = self._build_card(symbols, strategy_name)

        try:
            resp = requests.post(
                url,
                data=json.dumps(payload),
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            # 解析飞书真正的返回体
            resp_json = resp.json()

            # 飞书真正的成功标志是内部的 code == 0
            if resp.status_code != 200 or resp_json.get("code") != 0:
                logger.error(
                    f"飞书推送失败 [{webhook_key}] "
                    f"HTTP状态={resp.status_code} 飞书响应={resp.text}"
                )
            else:
                logger.info(f"飞书推送成功 [{webhook_key}]，共 {len(symbols)} 只股票")

        except requests.RequestException as exc:
            logger.error(f"飞书推送请求异常 [{webhook_key}]：{exc}")


    def send_llm_plan(self, orders, market_comment, risk_warning, model_used, trade_date):
        """推送 LLM 增强策略卡片到飞书。"""
        url = self.settings.get_webhook_url("recommend")

        order_lines = []
        for o in orders:
            sym = o.get("symbol", "")
            name = o.get("name", sym)
            weight = o.get("weight_pct", 0)
            thesis = o.get("thesis", "")
            risks = o.get("risks", [])
            xq = self._to_xueqiu_code(sym)
            pct_str = "{:.1f}%".format(weight * 100)
            link = "https://xueqiu.com/S/" + xq
            line = "**[{}]({})** ({})\n{}".format(name, link, pct_str, thesis)
            if risks:
                line += "\n⚠️ " + "；".join(risks[:2])
            order_lines.append(line)

        orders_text = "\n\n".join(order_lines) if order_lines else "（LLM 未生成买入订单）"

        elements = [
            {"tag": "div", "text": {"tag": "lark_md",
             "content": "**执行日：** {}\n**模型：** {}".format(trade_date, model_used)}},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
             "content": "**📊 市场判断**\n{}".format(market_comment or "无")}},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
             "content": "**🎯 买入建议（{} 只）**\n{}".format(len(orders), orders_text)}},
        ]
        if risk_warning:
            elements.append({"tag": "hr"})
            elements.append({"tag": "div", "text": {"tag": "lark_md",
                "content": "**🔴 风险警告**\n{}".format(risk_warning)}})

        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text",
                              "content": "🤖 LLM 增强策略 | {}".format(trade_date)},
                    "template": "purple",
                },
                "elements": elements,
            },
        }

        try:
            resp = requests.post(url, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=10)
            resp_json = resp.json()
            if resp.status_code != 200 or resp_json.get("code") != 0:
                logger.error("飞书LLM推送失败 HTTP={} resp={}".format(resp.status_code, resp.text))
            else:
                logger.info("飞书LLM推送成功，{} 只标的".format(len(orders)))
        except requests.RequestException as exc:
            logger.error("飞书LLM推送异常：{}".format(exc))

    def send_hold_review(self, reviews, summary, trade_date):
        """推送持仓审查卡片到飞书。"""
        url = self.settings.get_webhook_url("recommend")
        if not reviews:
            return

        lines = []
        for r in reviews:
            sym = r.get("symbol", "")
            name = r.get("name", sym)
            action = r.get("llm_action", r.get("action", "hold"))
            pnl = r.get("pnl_pct")
            reason = r.get("llm_reason") or r.get("reason", "")
            xq = self._to_xueqiu_code(sym)
            link = "https://xueqiu.com/S/" + xq

            icon = {"close": "\U0001f534", "reduce": "\U0001f7e1", "hold": "\U0001f7e2"}.get(action, "\u26aa")
            action_cn = {"close": "清仓", "reduce": "减仓", "hold": "持有"}.get(action, action)
            pnl_str = "{:+.1f}%".format(pnl) if pnl is not None else "N/A"

            line = "{} **[{}]({})** {} | {}\n{}".format(
                icon, name, link, action_cn, pnl_str, reason)
            lines.append(line)

        content = "\n\n".join(lines)

        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text",
                              "content": "\U0001f4cb \u6301\u4ed3\u5ba1\u67e5 | {}".format(trade_date)},
                    "template": "orange",
                },
                "elements": [
                    {"tag": "div", "text": {"tag": "lark_md",
                     "content": "**\U0001f4ca \u6574\u4f53\u8bc4\u4f30**\n{}".format(summary or "\u65e0")}},
                    {"tag": "hr"},
                    {"tag": "div", "text": {"tag": "lark_md",
                     "content": content}},
                ],
            },
        }

        try:
            resp = requests.post(url, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=10)
            resp_json = resp.json()
            if resp.status_code != 200 or resp_json.get("code") != 0:
                logger.error("\u98de\u4e66\u6301\u4ed3\u5ba1\u67e5\u63a8\u9001\u5931\u8d25 HTTP={} resp={}".format(resp.status_code, resp.text))
            else:
                logger.info("\u98de\u4e66\u6301\u4ed3\u5ba1\u67e5\u63a8\u9001\u6210\u529f\uff0c{} \u53ea\u6301\u4ed3".format(len(reviews)))
        except requests.RequestException as exc:
            logger.error("\u98de\u4e66\u6301\u4ed3\u5ba1\u67e5\u63a8\u9001\u5f02\u5e38\uff1a{}".format(exc))

    def send_close_summary(self, trade_date, daily=None, settled=0, partial=False,
                           market=None, orders=0):
        """收盘播报：纸上组合当日收益 + 今日计划 + 市场状态。

        每个交易日都会推一条（空仓也推），作为「系统还在跑」的确认。

        Args:
            trade_date: 交易日
            daily: store.compute_daily_pnl() 的返回值，可为 None
            settled: 今日新增的 5/10/20 日结算条数
            partial: 行情覆盖率不足时为 True（提示数字可能被 01:00 修正）
            market: 计划里的 market 字段（regime / 建议仓位 / gate_note）
            orders: 今日计划（上一交易日收盘生成）的订单数
        """
        url = self.settings.get_webhook_url("recommend")
        daily = daily or {}
        market = market or {}
        day_ret = float(daily.get("day_ret") or 0)
        n = int(daily.get("positions") or 0)
        winners = int(daily.get("winners") or 0)
        losers = int(daily.get("losers") or 0)
        entries = int(daily.get("entries") or 0)

        icon = "\U0001f7e2" if day_ret > 0 else ("\U0001f534" if day_ret < 0 else "\u26aa")
        color = "green" if day_ret > 0 else ("red" if day_ret < 0 else "grey")

        if n:
            head = "{} **{:+.2f}%**\n持仓 {} 只：涨 {} / 跌 {}{}".format(
                icon, day_ret, n, winners, losers,
                "，今日新建仓 {}".format(entries) if entries else "")
        else:
            head = "\u26aa **空仓**，今日无持仓收益"
        lines = ["**\U0001f4ca 纸上组合**\n{}".format(head)]

        # 今日计划：空仓时这是最有信息量的一条
        regime = market.get("regime")
        if regime:
            plan_txt = "{} 笔订单".format(orders) if orders else "无订单（无合格候选或已满仓）"
            gate = ""
            if market.get("gate_note"):
                gate = "\n<font color='orange'>{}</font>".format(market["gate_note"])
            lines.append("**\U0001f4cb 今日计划**\n{} · 市场 **{}**（建议仓位 {:.0f}%）{}{}".format(
                plan_txt, regime, float(market.get("max_exposure_pct") or 0),
                "" if market.get("effective_max_exposure_pct") in (None,) else
                "，实际上限 {:.0f}%".format(float(market["effective_max_exposure_pct"])),
                gate))
        elif orders:
            lines.append("**\U0001f4cb 今日计划**\n{} 笔订单".format(orders))

        lines.append("**\U0001f9fe 台账**\n{}".format(
            "今日新增 {} 条 5/10/20 日结算".format(settled) if settled else "今日无新增结算"))

        if partial:
            lines.append("**\u26a0\ufe0f 提示**\n收盘时行情尚未完全同步，以上为初步数字，"
                         "01:00 会用完整数据重算")
        if not n and not orders:
            lines.append("<font color='grey'>空仓期间每天收盘都会收到这条确认；"
                         "有买入计划或持仓收益时内容会自动变化</font>")
        lines.append("<font color='grey'>{} 收盘结算 · 明细见看板「实盘 / 纸上」</font>".format(trade_date))

        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text",
                              "content": "\U0001f4c5 收盘播报 | {}".format(trade_date)},
                    "template": color,
                },
                "elements": [
                    {"tag": "div", "text": {"tag": "lark_md", "content": x}} for x in lines
                ],
            },
        }

        try:
            resp = requests.post(url, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=10)
            resp_json = resp.json()
            if resp.status_code != 200 or resp_json.get("code") != 0:
                logger.error("飞书收盘播报失败 HTTP={} resp={}".format(resp.status_code, resp.text))
            else:
                logger.info("飞书收盘播报成功 {} {:+.2f}% 持仓{}".format(trade_date, day_ret, n))
        except requests.RequestException as exc:
            logger.error("飞书收盘播报异常：{}".format(exc))

    def send_research_notes(self, as_of, hypotheses, headline, market=None, recommendation=None):
        """每周研究周报：因子统计头条 + LLM 可验证假设。"""
        url = self.settings.get_webhook_url("recommend")
        market = market or {}
        lines = ["**\U0001f52c 因子统计（近120交易日 · T+5 · 样本≥50）**"]
        if headline:
            lines.append("\n".join(
                "{}：n={} 均值{:+.2f}% 超额{:+.2f}% 胜率{:.0f}%".format(
                    k, v["n"], v["mean_ret"], v["mean_excess"], v["win_rate"])
                for k, v in headline))
        else:
            lines.append("暂无样本达标的因子（回扫进行中）")
        if market.get("regime"):
            lines.append("**\U0001f321 市场**：{}（建议仓位 {:.0f}%）".format(
                market["regime"], float(market.get("max_exposure_pct") or 0)))
        lines.append("**\U0001f4a1 本周研究假设（≤3，待验证）**")
        if hypotheses:
            for h in hypotheses:
                lines.append("**{}** [{}] {}\n证据：{}\n验证：{}".format(
                    h["note_id"], h.get("validation_status") or "proposed",
                    h["hypothesis"], h["evidence"], h["validation_plan"]))
        else:
            lines.append("本周无新假设（LLM 未产出或降级）")
        if recommendation:
            lines.append("**\U0001f6a6 上线闸门建议**：{}（仅供人工决策）".format(recommendation))
        lines.append("<font color='grey'>{} 研究周报 · 假设不改交易参数，验证通过才考虑上线</font>".format(as_of))
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {"title": {"tag": "plain_text",
                                     "content": "\U0001f9ea 策略研究周报 | {}".format(as_of)},
                           "template": "blue"},
                "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": x}} for x in lines],
            },
        }
        try:
            resp = requests.post(url, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=10)
            rj = resp.json()
            if resp.status_code != 200 or rj.get("code") != 0:
                logger.error("飞书研究周报失败 HTTP={} resp={}".format(resp.status_code, resp.text))
            else:
                logger.info("飞书研究周报成功 {} 假设{}条".format(as_of, len(hypotheses)))
        except requests.RequestException as exc:
            logger.error("飞书研究周报异常：{}".format(exc))


    def send_oos_report(self, as_of, report):
        """月度样本外评估：A/B + 稳定性 + 压力 + 上线建议。"""
        url = self.settings.get_webhook_url("recommend")
        v = report.get("variants", {})
        lines = ["**\U0001f6a6 上线闸门建议：{}**".format(report.get("recommendation"))]
        lines.append("**\U0001f4ca 样本外 A/B（T+5 超额）**\n" + "\n".join(
            "{}：n={} 超额{} 胜率{}".format(
                k, x["n"],
                "{:+.2f}%".format(x["excess"]) if x["excess"] is not None else "—",
                "{}%".format(x["win"]) if x["win"] is not None else "—")
            for k, x in v.items()))
        tests = report.get("tests", {})
        if tests:
            lines.append("**\U0001f9ea 假设验证**\n" + "\n".join(
                "{}：{}".format(k, t.get("verdict")) for k, t in tests.items()))
        st = report.get("stress", {})
        if st.get("orders"):
            lines.append("**\U0001f4b0 成交/费用压力**\n成交率{}% · 均值{}% · 加0.2pp成本后{}%".format(
                st.get("fill_rate"), st.get("mean_ret"), st.get("stressed_ret")))
        lines.append("<font color='grey'>{} 样本外评估 · 建议不自动改配置，需人工确认</font>".format(as_of))
        payload = {"msg_type": "interactive", "card": {
            "header": {"title": {"tag": "plain_text", "content": "\U0001f9ed 样本外评估 | {}".format(as_of)},
                       "template": "purple"},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": x}} for x in lines]}}
        try:
            resp = requests.post(url, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=10)
            rj = resp.json()
            if resp.status_code != 200 or rj.get("code") != 0:
                logger.error("飞书OOS报告失败 HTTP={} resp={}".format(resp.status_code, resp.text))
            else:
                logger.info("飞书OOS报告成功 {} {}".format(as_of, report.get("recommendation")))
        except requests.RequestException as exc:
            logger.error("飞书OOS报告异常：{}".format(exc))
