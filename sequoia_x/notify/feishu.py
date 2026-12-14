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

    def send_close_summary(self, trade_date, daily=None, settled=0, partial=False):
        """收盘播报：纸上组合当日收益 + 今日结算情况。

        Args:
            trade_date: 交易日
            daily: store.compute_daily_pnl() 的返回值，可为 None
            settled: 今日新增的 5/10/20 日结算条数
            partial: 行情覆盖率不足时为 True（提示数字可能被 01:00 修正）
        """
        url = self.settings.get_webhook_url("recommend")
        daily = daily or {}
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
            head = "\u26aa 空仓，今日无持仓收益"

        lines = ["**\U0001f4ca 纸上组合**\n{}".format(head)]
        if settled:
            lines.append("**\U0001f9fe 台账**\n今日新增 {} 条 5/10/20 日结算".format(settled))
        if not settled and not n:
            lines.append("**\U0001f9fe 台账**\n今日无新增结算")
        if partial:
            lines.append("**\u26a0\ufe0f 提示**\n收盘时行情尚未完全同步，以上为初步数字，"
                         "01:00 会用完整数据重算")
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
                logger.info("飞书收盘播报成功 {} {:+.2f}%".format(trade_date, day_ret))
        except requests.RequestException as exc:
            logger.error("飞书收盘播报异常：{}".format(exc))
