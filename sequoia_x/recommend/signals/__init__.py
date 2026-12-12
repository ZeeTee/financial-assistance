"""可插拔信号集合。导入此包即注册所有信号。"""

# 现有 8 个信号
from sequoia_x.recommend.signals.turtle import TurtleBreakout  # noqa: F401
from sequoia_x.recommend.signals.ma_volume import MAVolumeCross  # noqa: F401
from sequoia_x.recommend.signals.rps import RPSStrong  # noqa: F401
from sequoia_x.recommend.signals.htf import HighTightFlag  # noqa: F401
from sequoia_x.recommend.signals.shakeout import LimitUpShakeout  # noqa: F401
from sequoia_x.recommend.signals.uptrend_ld import UptrendLimitDown  # noqa: F401
from sequoia_x.recommend.signals.industry_momentum import IndustryMomentum  # noqa: F401
from sequoia_x.recommend.signals.breakout60 import Breakout60  # noqa: F401

# 新增 8 个信号
from sequoia_x.recommend.signals.macd_cross import MACDGoldenCross  # noqa: F401
from sequoia_x.recommend.signals.boll_squeeze import BollSqueezeBreakout  # noqa: F401
from sequoia_x.recommend.signals.vol_price_div import VolPriceDivergence  # noqa: F401
from sequoia_x.recommend.signals.rsi_bounce import RSIOversoldBounce  # noqa: F401
from sequoia_x.recommend.signals.kdj_cross import KDJGoldenCross  # noqa: F401
from sequoia_x.recommend.signals.obv_trend import OBVTrend  # noqa: F401
from sequoia_x.recommend.signals.gap_up import GapUpContinuation  # noqa: F401
from sequoia_x.recommend.signals.mean_revert import MeanReversion  # noqa: F401

# ── 向后兼容：让 from sequoia_x.recommend.signals import SignalEngine 继续工作 ──
# signals.py（引擎）被此包遮蔽，需要显式重导出
import importlib as _il
_engine = _il.import_module("sequoia_x.recommend._signal_engine")
SignalEngine = _engine.SignalEngine
Snapshot = _engine.Snapshot
WARMUP = _engine.WARMUP
