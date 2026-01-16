# bot.py
# ============================
# Discord 選股機器人（台股）
# - /選股：用下拉選策略、市場、日期、Top、只看推薦、最小均量
# - 股票名稱保證中文：用 TWSE/OTC ISIN 清單做對照
# - 產出 HTML 報表並附檔回 Discord
# ============================

import os
import time
import ssl
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import discord
from discord import app_commands

warnings.filterwarnings("ignore")
requests.packages.urllib3.disable_warnings()
ssl._create_default_https_context = ssl._create_unverified_context


# =====================
# ✅ 全域設定
# =====================
設定 = {
    # yfinance 下載參數
    "抓取期間_短波段": "260d",
    "抓取期間_隔日衝": "220d",
    "連線逾時秒數": 12,

    # 掃描節奏（避免被擋）
    "每掃描幾檔休息": 25,
    "休息秒數": 1.0,

    # 指標參數
    "RSI期數": 14,
    "ATR期數": 14,

    # 共同過濾
    "過濾低價股": True,
    "最低股價": 10,
}

# 短波段偏多（3~10日）預設
短波段預設 = {
    "最少K棒數": 80,
    "20日均量下限": 800_000,
    "硬條件_收盤在MA20上": True,

    "MA5": 5,
    "MA20": 20,
    "MA60": 60,

    # 量增健康區
    "量增_下限": 1.1,
    "量增_上限": 2.5,
    "量增_爆量扣分門檻": 3.5,

    # RSI 健康區
    "RSI_健康下限": 50,
    "RSI_健康上限": 70,
    "RSI_過熱扣分門檻": 75,

    # ATR%
    "ATR%_加分門檻": 0.08,
    "ATR%_扣分門檻": 0.12,

    # 推薦分數
    "推薦分數下限": 12,

    # 下單價模式（短波段）
    "下單模式": "回踩MA5",          # "貼近現價" / "回踩MA5"
    "貼近現價_折價比例": 0.003,      # 0.3%
    "停利倍數": 1.06,               # +6%
}

# 隔日衝（1~2日）預設（你之前那套的精神，稍微簡化）
隔日衝預設 = {
    "最少K棒數": 80,
    "20日均量下限": 1_500_000,
    "硬條件_收盤在MA20上": True,
    "硬條件_量增下限": 1.3,

    "MA5": 5,
    "MA20": 20,
    "MA60": 60,

    "突破看幾日": 20,

    # 量能判讀
    "量增_良好": 1.3,
    "量增_更強": 2.0,
    "量增_太誇張": 6.0,

    # RSI（隔日衝較熱也可）
    "RSI_健康下限": 55,
    "RSI_健康上限": 80,
    "RSI_過熱扣分門檻": 88,

    # ATR%
    "ATR%_小加分": 0.08,
    "ATR%_太飄扣分": 0.14,

    # 推薦分數
    "推薦分數下限": 12,

    # 下單價模式（隔日衝）
    "下單模式": "貼近現價",         # "貼近現價" / "突破掛單" / "均線回踩"
    "貼近現價_折價比例": 0.004,
    "突破掛單_加價比例": 0.002,
    "ATR停損倍數": 1.2,
    "ATR停利倍數": 2.0,
}


# =====================
# 工具：指標
# =====================
def 計算RSI(收盤價: pd.Series, n: int = 14) -> pd.Series:
    變化 = 收盤價.diff()
    上漲 = (變化.where(變化 > 0, 0)).rolling(n).mean()
    下跌 = (-變化.where(變化 < 0, 0)).rolling(n).mean()
    rs = 上漲 / 下跌.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0)


def 計算ATR(df: pd.DataFrame, n: int = 14) -> pd.Series:
    高 = df["High"]
    低 = df["Low"]
    收 = df["Close"]
    昨收 = 收.shift(1)
    真實波幅 = pd.concat(
        [(高 - 低), (高 - 昨收).abs(), (低 - 昨收).abs()],
        axis=1
    ).max(axis=1)
    return 真實波幅.rolling(n).mean()


# =====================
# 台股清單 + 中文名（快取）
# =====================
_台股清單快取 = None
_中文名快取 = None
_快取時間戳 = 0


def 取得台股清單與中文名(市場: str = "all", 快取秒數: int = 6 * 60 * 60):
    """
    市場: all / listed / otc
      - listed: .TW
      - otc: .TWO
    """
    global _台股清單快取, _中文名快取, _快取時間戳

    now = time.time()
    if _台股清單快取 is not None and (now - _快取時間戳) < 快取秒數:
        all_list, name_map = _台股清單快取, _中文名快取
    else:
        headers = {"User-Agent": "Mozilla/5.0"}
        sources = [
            ("https://isin.twse.com.tw/isin/C_public.jsp?strMode=2", ".TW"),   # 上市
            ("https://isin.twse.com.tw/isin/C_public.jsp?strMode=4", ".TWO"),  # 上櫃
        ]

        股票清單 = []
        名稱對照 = {}

        for url, suffix in sources:
            r = requests.get(url, headers=headers, timeout=20, verify=False)
            r.encoding = "big5"
            df = pd.read_html(r.text)[0]
            for i in range(2, len(df)):
                cell = str(df.iloc[i, 0])
                if "　" in cell:
                    parts = cell.split("　")
                    code = parts[0].strip()
                    cname = parts[1].strip() if len(parts) > 1 else ""
                    if len(code) == 4 and code.isdigit():
                        full = code + suffix
                        股票清單.append(full)
                        if cname:
                            名稱對照[full] = cname

        all_list = sorted(list(set(股票清單)))
        name_map = 名稱對照

        _台股清單快取 = all_list
        _中文名快取 = name_map
        _快取時間戳 = now

    # 市場過濾
    if 市場 == "listed":
        filtered = [x for x in all_list if x.endswith(".TW")]
    elif 市場 == "otc":
        filtered = [x for x in all_list if x.endswith(".TWO")]
    else:
        filtered = list(all_list)

    return filtered, name_map


# =====================
# 下單價建議
# =====================
def 建議下單價_短波段(現價: float, MA5: float, cfg: dict) -> float:
    if cfg["下單模式"] == "貼近現價":
        折價 = cfg["貼近現價_折價比例"]
        return round(現價 * (1 - 折價), 2)
    return round(MA5, 2)


def 建議下單價_隔日衝(現價: float, MA5: float, 近N日高點: float, cfg: dict) -> float:
    模式 = cfg["下單模式"]
    if 模式 == "貼近現價":
        return round(現價 * (1 - cfg["貼近現價_折價比例"]), 2)
    if 模式 == "突破掛單":
        return round(近N日高點 * (1 + cfg["突破掛單_加價比例"]), 2)
    return round(MA5, 2)


# =====================
# ✅ 短波段偏多打分（只用 <= 判斷日）
# =====================
def 短波段偏多打分(df_full: pd.DataFrame, 判斷日: pd.Timestamp, cfg: dict, 最小20日均量: int) -> dict | None:
    df = df_full.loc[df_full.index <= 判斷日].copy()
    if df.empty or len(df) < cfg["最少K棒數"]:
        return None
    if 判斷日 not in df.index:
        return None

    收盤 = df["Close"]
    成交量 = df["Volume"]

    現價 = float(收盤.loc[判斷日])
    現量 = float(成交量.loc[判斷日])

    if 設定["過濾低價股"] and 現價 < 設定["最低股價"]:
        return None

    MA5序列 = 收盤.rolling(cfg["MA5"]).mean()
    MA20序列 = 收盤.rolling(cfg["MA20"]).mean()
    MA60序列 = 收盤.rolling(cfg["MA60"]).mean()

    MA5 = float(MA5序列.loc[判斷日])
    MA20 = float(MA20序列.loc[判斷日])
    MA60 = float(MA60序列.loc[判斷日])

    五日均量 = float(成交量.rolling(5).mean().loc[判斷日])
    二十日均量 = float(成交量.rolling(20).mean().loc[判斷日])

    # ✅ 均量門檻：用使用者輸入覆蓋預設
    if 二十日均量 < max(cfg["20日均量下限"], 最小20日均量):
        return None
    if cfg["硬條件_收盤在MA20上"] and not (現價 > MA20):
        return None

    if pd.isna(五日均量) or 五日均量 <= 0:
        量增倍數 = 0.0
    else:
        量增倍數 = 現量 / 五日均量

    RSI = float(計算RSI(收盤, 設定["RSI期數"]).loc[判斷日])
    ATR = float(計算ATR(df, 設定["ATR期數"]).loc[判斷日])
    ATR百分比 = (ATR / 現價) if 現價 else 0.0

    # MA20 方向（判斷日 vs 5日前）
    try:
        MA20前 = float(MA20序列.loc[:判斷日].iloc[-6])
    except:
        MA20前 = MA20
    MA20上升 = MA20 >= MA20前

    # 低點墊高（近10日低 >= 前10日低）
    look = 收盤.loc[:判斷日]
    if len(look) >= 25:
        近10低 = float(look.iloc[-10:].min())
        前10低 = float(look.iloc[-20:-10].min())
        低點墊高 = 近10低 >= 前10低
    else:
        低點墊高 = False

    分數 = 0

    # 趨勢
    if 現價 > MA20:
        分數 += 3
    if MA20上升:
        分數 += 2

    # 均線結構
    if MA5 > MA20:
        分數 += 2
    if MA20 > MA60:
        分數 += 1

    # 量能健康回流
    if cfg["量增_下限"] <= 量增倍數 <= cfg["量增_上限"]:
        分數 += 3
    elif 量增倍數 >= cfg["量增_爆量扣分門檻"]:
        分數 -= 1

    # RSI
    if cfg["RSI_健康下限"] <= RSI <= cfg["RSI_健康上限"]:
        分數 += 3
    elif RSI > cfg["RSI_過熱扣分門檻"]:
        分數 -= 2

    # 波動
    if ATR百分比 <= cfg["ATR%_加分門檻"]:
        分數 += 1
    elif ATR百分比 > cfg["ATR%_扣分門檻"]:
        分數 -= 2

    if 低點墊高:
        分數 += 1

    進場 = 建議下單價_短波段(現價, MA5, cfg)

    # 出場建議（短波段）
    停損_ma20 = round(MA20 * 0.995, 2)
    停損_pct = round(進場 * 0.97, 2)
    停損 = max(停損_ma20, 停損_pct)
    停利 = round(進場 * cfg["停利倍數"], 2)

    return {
        "分數": int(分數),
        "現價": round(現價, 2),
        "建議下標": round(float(進場), 2),
        "停利": float(停利),
        "停損": float(停損),
        "MA5": round(MA5, 2),
        "MA20": round(MA20, 2),
        "MA60": round(MA60, 2),
        "20日均量": int(二十日均量),
        "量增倍數": round(float(量增倍數), 2),
        "RSI": round(float(RSI), 1),
        "ATR%": round(float(ATR百分比), 3),
        "MA20上升": bool(MA20上升),
        "低點墊高": bool(低點墊高),
    }


# =====================
# ✅ 隔日衝打分（只用 <= 判斷日）
# =====================
def 隔日衝打分(df_full: pd.DataFrame, 判斷日: pd.Timestamp, cfg: dict, 最小20日均量: int) -> dict | None:
    df = df_full.loc[df_full.index <= 判斷日].copy()
    if df.empty or len(df) < cfg["最少K棒數"]:
        return None
    if 判斷日 not in df.index:
        return None

    收盤 = df["Close"]
    成交量 = df["Volume"]

    現價 = float(收盤.loc[判斷日])
    現量 = float(成交量.loc[判斷日])

    if 設定["過濾低價股"] and 現價 < 設定["最低股價"]:
        return None

    MA5序列 = 收盤.rolling(cfg["MA5"]).mean()
    MA20序列 = 收盤.rolling(cfg["MA20"]).mean()
    MA60序列 = 收盤.rolling(cfg["MA60"]).mean()

    MA5 = float(MA5序列.loc[判斷日])
    MA20 = float(MA20序列.loc[判斷日])
    MA60 = float(MA60序列.loc[判斷日])

    五日均量 = float(成交量.rolling(5).mean().loc[判斷日])
    二十日均量 = float(成交量.rolling(20).mean().loc[判斷日])

    if 二十日均量 < max(cfg["20日均量下限"], 最小20日均量):
        return None
    if cfg["硬條件_收盤在MA20上"] and not (現價 > MA20):
        return None

    if pd.isna(五日均量) or 五日均量 <= 0:
        量增倍數 = 0.0
    else:
        量增倍數 = 現量 / 五日均量

    if 量增倍數 < cfg["硬條件_量增下限"]:
        return None

    RSI = float(計算RSI(收盤, 設定["RSI期數"]).loc[判斷日])
    ATR = float(計算ATR(df, 設定["ATR期數"]).loc[判斷日])
    ATR百分比 = (ATR / 現價) if 現價 else 0.0

    # 近N日收盤新高（排除判斷日）
    N = cfg["突破看幾日"]
    look = 收盤.loc[:判斷日]
    if len(look) >= (N + 1):
        近N日高點 = float(look.iloc[-(N + 1):-1].max())
    else:
        近N日高點 = float(look.iloc[:-1].max())

    是否突破 = 現價 >= 近N日高點

    # MA20 方向：判斷日 vs 5天前
    try:
        MA20前 = float(MA20序列.loc[:判斷日].iloc[-6])
    except:
        MA20前 = MA20
    MA20上升 = MA20 > MA20前

    分數 = 0

    # 量能
    if 量增倍數 >= cfg["量增_良好"]:
        分數 += 5
    if 量增倍數 >= cfg["量增_更強"]:
        分數 += 2
    if 量增倍數 > cfg["量增_太誇張"]:
        分數 -= 2

    # 突破
    if 是否突破:
        分數 += 5

    # 趨勢
    if MA20上升:
        分數 += 2
    if MA5 > MA20 > MA60:
        分數 += 2
    elif MA5 > MA20:
        分數 += 1

    # RSI
    if cfg["RSI_健康下限"] <= RSI <= cfg["RSI_健康上限"]:
        分數 += 2
    elif RSI > cfg["RSI_過熱扣分門檻"]:
        分數 -= 2

    # ATR%
    if ATR百分比 < cfg["ATR%_小加分"]:
        分數 += 1
    elif ATR百分比 > cfg["ATR%_太飄扣分"]:
        分數 -= 2

    # 下單價
    進場 = 建議下單價_隔日衝(現價, MA5, 近N日高點, cfg)

    # ATR 停損停利
    if ATR and not pd.isna(ATR) and ATR > 0:
        停損 = round(進場 - ATR * cfg["ATR停損倍數"], 2)
        停利 = round(進場 + ATR * cfg["ATR停利倍數"], 2)
    else:
        停利 = round(現價 * 1.06, 2)
        停損 = round(MA20 * 0.99, 2)

    return {
        "分數": int(分數),
        "現價": round(現價, 2),
        "建議下標": round(float(進場), 2),
        "停利": float(停利),
        "停損": float(停損),
        "MA5": round(MA5, 2),
        "MA20": round(MA20, 2),
        "MA60": round(MA60, 2),
        "20日均量": int(二十日均量),
        "量增倍數": round(float(量增倍數), 2),
        "RSI": round(float(RSI), 1),
        "ATR%": round(float(ATR百分比), 3),
        "突破": bool(是否突破),
        "MA20上升": bool(MA20上升),
    }


# =====================
# HTML 報表（不使用 pandas Styler，避免你之前的錯）
# =====================
def 產生HTML(df: pd.DataFrame, 檔名: str, 標題: str, 推薦門檻: int):
    css = """
    <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", Arial, sans-serif; margin: 16px; }
    h1 { font-size: 20px; margin: 0 0 8px 0; }
    .meta { margin: 8px 0 14px 0; color:#555; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; font-size: 13px; }
    th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: center; white-space: nowrap; }
    th { background: #f5f5f5; position: sticky; top: 0; z-index: 1; }
    tr:nth-child(even) { background: #fcfcfc; }
    tr:hover { background: #fff7d6; }
    .score-high td { background: #e8f0ff; font-weight: 700; }
    .score-mid  td { background: #f3f4f6; font-weight: 700; }
    </style>
    """

    df2 = df.copy()
    table_html = df2.to_html(index=False, escape=False)

    rows = table_html.split("<tr")
    new_rows = [rows[0]]
    cols = list(df2.columns)
    score_idx = cols.index("分數")

    for part in rows[1:]:
        if "<th" in part:
            new_rows.append("<tr" + part)
            continue

        tds = part.split("<td")
        if len(tds) <= score_idx + 1:
            new_rows.append("<tr" + part)
            continue

        score_cell = tds[score_idx + 1]
        score_str = score_cell.split(">")[1].split("<")[0].strip()
        try:
            score_val = int(float(score_str))
        except:
            score_val = 0

        cls = ""
        if score_val >= max(推薦門檻 + 2, 14):
            cls = ' class="score-high"'
        elif score_val >= 推薦門檻:
            cls = ' class="score-mid"'
        new_rows.append(f"<tr{cls}" + part)

    table_html = "<tr".join(new_rows)

    html = f"""
    <html><head><meta charset="utf-8">{css}</head>
    <body>
      <h1>{標題}</h1>
      <div class="meta">生成時間：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
      {table_html}
    </body></html>
    """
    with open(檔名, "w", encoding="utf-8") as f:
        f.write(html)


# =====================
# 掃描主函式（給 Discord 指令呼叫）
# =====================
def 執行掃描(
    strategy: str,
    date: str,
    market: str,
    top_n: int,
    只看推薦: bool,
    最小20日均量: int,
):
    判斷日 = pd.Timestamp(date)

    股票清單, 中文名 = 取得台股清單與中文名(市場=market)

    if strategy == "swing":
        cfg = dict(短波段預設)
        period = 設定["抓取期間_短波段"]
        推薦門檻 = cfg["推薦分數下限"]
    else:
        cfg = dict(隔日衝預設)
        period = 設定["抓取期間_隔日衝"]
        推薦門檻 = cfg["推薦分數下限"]

    結果 = []
    for i, code in enumerate(股票清單):
        if i % 設定["每掃描幾檔休息"] == 0 and i > 0:
            time.sleep(設定["休息秒數"])

        try:
            df_full = yf.download(
                code,
                period=period,
                progress=False,
                auto_adjust=True,
                timeout=設定["連線逾時秒數"]
            )
            if df_full.empty:
                continue

            if strategy == "swing":
                item = 短波段偏多打分(df_full, 判斷日, cfg, 最小20日均量)
            else:
                item = 隔日衝打分(df_full, 判斷日, cfg, 最小20日均量)

            if item is None:
                continue

            item["代碼"] = code
            item["名稱(中文)"] = 中文名.get(code, code.replace(".TW", "").replace(".TWO", ""))

            結果.append(item)
        except:
            continue

    if not 結果:
        return None, 判斷日, 推薦門檻, "沒有任何股票通過條件（可能日期沒資料/門檻太高/資料源異常）"

    結果 = sorted(結果, key=lambda x: x["分數"], reverse=True)
    df = pd.DataFrame(結果)

    if 只看推薦:
        df = df[df["分數"] >= 推薦門檻].copy()

    df = df.head(top_n).copy()

    # 欄位排列（策略不同，欄位不同）
    base_cols = ["分數", "代碼", "名稱(中文)", "現價", "建議下標", "停利", "停損",
                 "MA5", "MA20", "MA60", "20日均量", "量增倍數", "RSI", "ATR%"]

    if strategy == "swing":
        extra = ["MA20上升", "低點墊高"]
        for c in extra:
            if c in df.columns:
                df[c] = df[c].apply(lambda x: "Y" if bool(x) else "")
        cols = base_cols + ["MA20上升", "低點墊高"]
    else:
        extra = ["突破", "MA20上升"]
        for c in extra:
            if c in df.columns:
                df[c] = df[c].apply(lambda x: "Y" if bool(x) else "")
        cols = base_cols + ["突破", "MA20上升"]

    # 某些欄位可能不存在（保險）
    cols = [c for c in cols if c in df.columns]
    df = df[cols]

    return df, 判斷日, 推薦門檻, ""


# =====================
# Discord Bot
# =====================
DISCORD_TOKEN = os.getenv("", "OTQzNTAwNDMwOTgwMjkyNjkw.GlJUGT.iOnd_gL1_-qkBxcXI46bP4kKBplhlhuxwkJJ9I").strip()
if not DISCORD_TOKEN:
    print("⚠️ 請先設定環境變數 DISCORD_TOKEN（或在程式內直接填 token，但不建議）")


class MyClient(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.tree.sync()
        print("✅ Slash commands 已同步完成")


client = MyClient()


@client.event
async def on_ready():
    print(f"✅ Bot 已上線：{client.user}")


# ---------------------
# ✅ /選股（你要的）
# ---------------------
策略選項 = [
    app_commands.Choice(name="短波段偏多（3~10日）", value="swing"),
    app_commands.Choice(name="隔日衝（1~2日）", value="daytrade"),
]

市場選項 = [
    app_commands.Choice(name="全部（上市+上櫃）", value="all"),
    app_commands.Choice(name="只看上市", value="listed"),
    app_commands.Choice(name="只看上櫃", value="otc"),
]


@client.tree.command(name="選股", description="用下拉選策略/市場，輸入日期，直接產生選股清單（中文名 + HTML）")
@app_commands.describe(
    strategy="策略（下拉）",
    market="市場（下拉）",
    date="判斷日 YYYY-MM-DD（不填=今天）",
    top="回傳前幾名（預設40，最多80）",
    only_reco="只顯示推薦（分數>=門檻）",
    min_vol="最小20日均量（股），例如 800000；不填=用策略預設"
)
@app_commands.choices(strategy=策略選項, market=市場選項)
async def pick_stock(
    interaction: discord.Interaction,
    strategy: app_commands.Choice[str],
    market: app_commands.Choice[str],
    date: str | None = None,
    top: int = 40,
    only_reco: bool = True,
    min_vol: int = 0
):
    await interaction.response.defer(thinking=True)

    # top 限制
    top = max(5, min(int(top), 80))

    # 日期預設今天（你也可以改成「昨天」；但這裡照你想要可選日期）
    if not date or not date.strip():
        date = datetime.now().strftime("%Y-%m-%d")

    # 日期格式檢查
    try:
        pd.Timestamp(date)
    except:
        await interaction.followup.send("⚠️ 日期格式錯誤，請用 YYYY-MM-DD，例如 2026-01-14")
        return

    # 均量門檻（0 代表用策略預設）
    min_vol = int(min_vol) if min_vol else 0

    df, 判斷日, 推薦門檻, err = 執行掃描(
        strategy=strategy.value,
        date=date,
        market=market.value,
        top_n=top,
        只看推薦=bool(only_reco),
        最小20日均量=min_vol,
    )

    if err:
        await interaction.followup.send(f"⚠️ {err}")
        return

    # 文字預覽 Top 10
    preview = df.head(min(10, len(df))).copy()

    lines = []
    for _, r in preview.iterrows():
        score = int(float(r["分數"]))
        tag = "✅" if score >= 推薦門檻 else "—"
        lines.append(
            f"{tag} 分數{score}｜{r['名稱(中文)']}({r['代碼']})｜現價{r['現價']}｜"
            f"下標{r['建議下標']}｜RSI{r.get('RSI','')}｜量增{r.get('量增倍數','')}x"
        )

    策略中文 = "短波段偏多（3~10日）" if strategy.value == "swing" else "隔日衝（1~2日）"
    市場中文 = "全部" if market.value == "all" else ("上市" if market.value == "listed" else "上櫃")

    msg = (
        f"📈 **選股結果**\n"
        f"- 策略：{策略中文}\n"
        f"- 市場：{市場中文}\n"
        f"- 判斷日：{判斷日.date()}\n"
        f"- 推薦門檻：分數 ≥ {推薦門檻}｜只看推薦：{'是' if only_reco else '否'}\n"
        f"- 回傳：Top {len(df)}（預覽 Top {len(preview)}）\n\n"
        + "\n".join(lines)
        + "\n\n（完整名單已附上 HTML 報表）"
    )

    # HTML 報表
    filename = f"選股_{strategy.value}_{market.value}_{判斷日.date()}_Top{len(df)}.html"
    title = f"選股報表｜{策略中文}｜市場{市場中文}｜判斷日 {判斷日.date()}｜Top {len(df)}"
    產生HTML(df, filename, title, 推薦門檻)

    await interaction.followup.send(
        content=msg,
        file=discord.File(fp=filename, filename=filename)
    )

    # 清理檔案
    try:
        os.remove(filename)
    except:
        pass


if __name__ == "__main__":
    client.run(DISCORD_TOKEN)
