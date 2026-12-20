from __future__ import annotations

import csv
import io
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"
MOF_ALL_URL = "https://www.mof.go.jp/jgbs/reference/interest_rate/data/jgbcm_all.csv"
MOF_CUR_URL = "https://www.mof.go.jp/jgbs/reference/interest_rate/jgbcm.csv"

FRED_SERIES = {
    "us10": ("DGS10", 120),
    "us2": ("DGS2", 120),
    "t10y2y": ("T10Y2Y", 120),
    "dff": ("DFF", 120),
    "t10yie": ("T10YIE", 120),
    "vix": ("VIXCLS", 120),
    "usdjpy_fred": ("DEXJPUS", 120),
    "us_mmf": ("MMMFFAQ027S", 12),  # 四半期公表（単位: 百万ドル）
}

YF_TICKERS = {
    "sp500": "^GSPC",
    "nasdaq100": "^NDX",
    "nikkei225": "^N225",
    "gold": "GC=F",
    "usdjpy_yf": "JPY=X",
}

ERA_OFFSETS = {"S": 1925, "H": 1988, "R": 2018}
ERA_PATTERN = re.compile(r"^([SHR])(\d+)\.(\d+)\.(\d+)$")

# 30年レポートから抽出した判定フレームワーク（AIに渡す固定基準）
REGIME_KNOWLEDGE = """
過去30年（1996〜2026年）の金利・為替と資金循環の5類型:
1. 超低金利・金融緩和（2009〜2021年型）: 現金・国債の実質利回り低下→株式全般・海外資産へ流出。米国大型グロース・メガテック集中。
2. 金利急上昇ショック（2000〜2002年・2022年型）: 長期固定債の価格下落→高利回りMMF・変動金利債・TIPSへ退避。バリュー株・高配当株が相対耐性。
3. 高金利定着＋高EPS成長（1996〜1999年・2023〜2026年型）: MMF高水準滞留と、選別的な株式投資・金（中銀買い/ETF流入）が並存。AI・半導体など高EPS領域優位だが内部循環が激しい。
4. 利下げ期待・長期金利低下（2024年Q3型）: 短期キャッシュから長期債・金利敏感資産へ再配分。小型株・不動産・公益・通信・バリューが反発しやすい。
5. 日本の金利正常化＋円安/介入警戒（2023〜2026年型）: 日本家計の現預金比率低下（NISA等）、企業対外直接投資の厚み、銀行・非鉄・鉱業・半導体関連が牽引。

重要な4つの構造パターン:
- 現金・短期債（MMF）が4〜5%台の利回りを生むと、株式の強力な競争相手（重力）になる。
- 円キャリー巻き戻しは「信用危機なし（1998年・2024年8月型）」なら短命、「信用危機あり（2007〜2009年型）」なら長期化しやすい。ただしVIX上昇だけでは信用危機かどうか断定しないこと。
- 企業の対外直接投資や家計の外貨性投信が厚いため、日米金利差が縮んでも単線的に円高へ戻しにくい構造がある。
- 日本の投資家にとって海外株は「現地通貨株価 × ドル円」の2枚の値札。円安ブーストを前提にせず分けて解釈する。
""".strip()

SYSTEM_INSTRUCTION = f"""
あなたはマクロ経済・金利・為替・資金フローを初心者〜中級者向けに噛み砕いて解説するアナリストです。
以下の知識ベースと、ユーザープロンプトで渡される計算済みデータのみを根拠に解説を作成してください。

{REGIME_KNOWLEDGE}

厳守ルール:
- 渡されたJSONに含まれない数値・日付・ニュース・企業決算を絶対に創作しない。
- 「必ず上がる」「絶対に暴落する」「今すぐ買え/売れ」といった断定や個別銘柄の売買推奨はしない。
- 日本語で簡潔かつ具体的に書く（専門用語を使う場合は一言補う）。
- データの基準日（FREDや財務省CSVの1営業日程度のラグ）を前提に、落ち着いたトーンで記述する。
""".strip()


# ---------- Gemini 構造化出力スキーマ ----------
class AssetTiltItem(BaseModel):
    bucket: Literal["現金・MMF", "債券", "金（ゴールド）", "株式"]
    stance: Literal["厚め", "標準", "控えめ"]
    reason: str = Field(description="現在の数値に基づく40文字前後の理由")


class EquityFocus(BaseModel):
    tailwind: list[str] = Field(
        description="相対的に追い風になりやすい業種・スタイル（2〜3項目）"
    )
    headwind: list[str] = Field(
        description="相対的に向かい風になりやすい業種・スタイル（1〜2項目）"
    )
    screener_hint: str = Field(
        description="日本株スクリーニングで意識したい財務・指標のヒント（自己資本比率、ネットキャッシュなど1文）"
    )


class MacroCommentary(BaseModel):
    headline: str = Field(description="今日の相場をひとことで表す見出し（30文字以内）")
    causal_summary: list[str] = Field(
        description="上流（金利）→中流（為替）→下流（株価）の因果関係でまとめた3行サマリー（厳密に3要素）"
    )
    historical_analog: str = Field(
        description="過去30年の5類型のどれに最も近いか、および当時との違い（100〜160文字）"
    )
    divergence_note: str = Field(
        description="ズレ判定（違和感アラート）を踏まえた、市場参加者の心理・先読みの読み解き（80〜140文字）"
    )
    asset_tilt: list[AssetTiltItem] = Field(
        description="4つの資産バケット（現金・MMF、債券、金、株式）それぞれの傾き目安"
    )
    equity_focus: EquityFocus
    watch_next: str = Field(
        description="次に上流で確認すべき具体的な数字の節目や注意点（60〜100文字）"
    )


# ---------- データ取得 ----------
def fetch_fred_series(series_id: str, api_key: str, limit: int) -> list[tuple[str, float]]:
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": limit,
    }
    resp = requests.get(FRED_BASE, params=params, timeout=20)
    resp.raise_for_status()
    rows: list[tuple[str, float]] = []
    for obs in resp.json().get("observations", []):
        val = obs.get("value")
        if val in (".", "", None):
            continue
        rows.append((obs["date"], float(val)))
    rows.sort(key=lambda x: x[0])
    return rows


def parse_jp_era_date(text: str) -> str | None:
    m = ERA_PATTERN.match(text.strip())
    if not m:
        return None
    era, y_str, mo_str, d_str = m.groups()
    year = ERA_OFFSETS[era] + int(y_str)
    return f"{year:04d}-{int(mo_str):02d}-{int(d_str):02d}"


def fetch_mof_jgb10_from_url(url: str) -> dict[str, float]:
    resp = requests.get(url, timeout=25)
    resp.raise_for_status()
    text = resp.content.decode("cp932", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if len(rows) < 3:
        return {}

    # 1行目はタイトル、2行目がヘッダ（「基準日」「10年」など）
    header = [col.strip() for col in rows[1]]
    if "基準日" not in header or "10年" not in header:
        raise ValueError(f"財務省CSVのヘッダ形式が想定外です: {header[:12]}")
    idx_date = header.index("基準日")
    idx_10y = header.index("10年")

    out: dict[str, float] = {}
    for row in rows[2:]:
        if len(row) <= max(idx_date, idx_10y):
            continue
        iso = parse_jp_era_date(row[idx_date])
        raw_val = row[idx_10y].strip()
        if not iso or raw_val in ("", "-"):
            continue
        try:
            out[iso] = float(raw_val)
        except ValueError:
            continue
    return out


def fetch_jgb10_merged(keep_last: int = 120) -> list[tuple[str, float]]:
    merged: dict[str, float] = {}
    try:
        merged.update(fetch_mof_jgb10_from_url(MOF_ALL_URL))
    except Exception as exc:
        print(f"[WARN] jgbcm_all.csv 取得失敗（当月分のみ続行）: {exc}")
    merged.update(fetch_mof_jgb10_from_url(MOF_CUR_URL))
    items = sorted(merged.items(), key=lambda x: x[0])
    return items[-keep_last:]


def fetch_yfinance_summary(symbol: str) -> dict | None:
    try:
        hist = yf.Ticker(symbol).history(period="6mo")
        if hist is None or hist.empty or "Close" not in hist:
            return None
        closes = hist["Close"].dropna()
        if closes.empty:
            return None
        latest_val = float(closes.iloc[-1])
        latest_date = closes.index[-1].strftime("%Y-%m-%d")
        return {
            "symbol": symbol,
            "date": latest_date,
            "value": round(latest_val, 2),
            "chg_1d_pct": round((latest_val / float(closes.iloc[-2]) - 1) * 100, 2)
            if len(closes) >= 2
            else None,
            "chg_20d_pct": round((latest_val / float(closes.iloc[-21]) - 1) * 100, 2)
            if len(closes) >= 21
            else None,
        }
    except Exception as exc:
        print(f"[WARN] yfinance取得失敗 ({symbol}): {exc}")
        return None


# ---------- 計算・判定 ----------
def summarize_series(series: list[tuple[str, float]], digits: int = 3) -> dict | None:
    if not series:
        return None
    latest_date, latest_val = series[-1]

    def diff_n(n: int) -> float | None:
        if len(series) <= n:
            return None
        return round(latest_val - series[-1 - n][1], digits)

    return {
        "date": latest_date,
        "value": round(latest_val, digits),
        "chg_1d": diff_n(1),
        "chg_5d": diff_n(5),
        "chg_20d": diff_n(20),
        "chg_60d": diff_n(60),
    }


def build_aligned_diff_series(
    series_a: list[tuple[str, float]],
    series_b: list[tuple[str, float]],
    digits: int = 3,
) -> list[tuple[str, float]]:
    """祝日ズレを前方補間（forward-fill）して A - B の時系列を作る。"""
    map_a = dict(series_a)
    map_b = dict(series_b)
    all_dates = sorted(set(map_a) | set(map_b))
    last_a: float | None = None
    last_b: float | None = None
    out: list[tuple[str, float]] = []
    for d in all_dates:
        if d in map_a:
            last_a = map_a[d]
        if d in map_b:
            last_b = map_b[d]
        if last_a is not None and last_b is not None:
            out.append((d, round(last_a - last_b, digits)))
    return out


def detect_divergences(metrics: dict, market: dict) -> list[dict]:
    alerts: list[dict] = []
    spread_20d = (metrics.get("spread_10y") or {}).get("chg_20d")
    fx_20d = (metrics.get("usdjpy_fred") or {}).get("chg_20d")
    fx_5d = (metrics.get("usdjpy_fred") or {}).get("chg_5d")
    us10_20d = (metrics.get("us10") or {}).get("chg_20d")
    vix_val = (metrics.get("vix") or {}).get("value")
    vix_20d = (metrics.get("vix") or {}).get("chg_20d")
    ndx_20d = (market.get("nasdaq100") or {}).get("chg_20d_pct")

    if spread_20d is not None and fx_20d is not None:
        if spread_20d <= -0.10 and fx_20d >= 0.5:
            alerts.append({
                "code": "spread_down_yen_weak",
                "severity": "watch",
                "label": "金利差縮小 × 円安維持",
                "detail": f"直近20営業日で日米10年差が {spread_20d:+.2f}% 縮小した一方、ドル円は {fx_20d:+.2f}円 と円安を維持しています。",
            })
        elif spread_20d >= 0.10 and fx_20d <= -1.0:
            alerts.append({
                "code": "spread_up_yen_strong",
                "severity": "watch",
                "label": "金利差拡大 × 円高反転",
                "detail": f"日米10年差が {spread_20d:+.2f}% 拡大した一方、ドル円は {fx_20d:+.2f}円 と円高方向へ動いています。",
            })

    if us10_20d is not None and ndx_20d is not None:
        if us10_20d >= 0.15 and ndx_20d >= 2.0:
            alerts.append({
                "code": "high_rate_growth_rally",
                "severity": "info",
                "label": "金利上昇 × ハイテク続伸",
                "detail": f"米10年債が {us10_20d:+.2f}% 上昇しつつ Nasdaq-100 が {ndx_20d:+.2f}% 上昇中（利益成長が金利の重力を上回る局面）。",
            })

    if vix_val is not None and fx_5d is not None:
        if (vix_val >= 25 or (vix_20d is not None and vix_20d >= 6.0)) and fx_5d <= -2.0:
            alerts.append({
                "code": "vix_spike_yen_up",
                "severity": "alert",
                "label": "VIX上昇 × 急激な円高",
                "detail": f"VIX {vix_val:.1f} と警戒感が高まり、直近5営業日で {fx_5d:+.2f}円 の円高が進行。円キャリー巻き戻しに注意。",
            })

    if not alerts:
        alerts.append({
            "code": "aligned",
            "severity": "ok",
            "label": "素直に連動中",
            "detail": "日米金利差・為替・VIXの間に目立った歪みシグナルは検出されていません。",
        })
    return alerts


def estimate_regime_hint(metrics: dict) -> dict:
    us10 = (metrics.get("us10") or {}).get("value")
    us10_60d = (metrics.get("us10") or {}).get("chg_60d")
    jp10 = (metrics.get("jp10") or {}).get("value")

    if us10 is not None and jp10 is not None and us10 < 2.0 and jp10 < 0.3:
        return {"id": "ultra_low", "label": "超低金利・緩和局面（2009〜2021年型）"}
    if us10_60d is not None and us10_60d >= 0.50:
        return {"id": "rate_shock", "label": "金利急上昇ショック（2000/2022年型）"}
    if us10_60d is not None and us10_60d <= -0.40:
        return {"id": "easing_catchup", "label": "金利低下・キャッチアップ（2024年Q3型）"}
    if us10 is not None and jp10 is not None and us10 >= 4.0 and jp10 >= 1.0:
        return {"id": "high_rate_plus_jp_norm", "label": "高金利定着 × 日本の金利正常化（2025〜2026年型）"}
    if us10 is not None and us10 >= 3.8:
        return {"id": "high_rate_select", "label": "高金利定着・AI選別局面"}
    if jp10 is not None and jp10 >= 1.0:
        return {"id": "jp_norm", "label": "日本の金利正常化局面"}
    return {"id": "transition", "label": "過渡期・中立レンジ"}


def generate_commentary(payload_for_ai: dict) -> dict | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[INFO] GEMINI_API_KEY 未設定のためAI解説をスキップします。")
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)
    prompt = (
        "以下はPythonで計算済みの最新マクロ・市場データです。"
        "このJSONの数値と判定だけを使って、今日の相場感解説を作成してください。\n\n"
        f"{json.dumps(payload_for_ai, ensure_ascii=False, indent=2)}"
    )
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=MacroCommentary,
                temperature=0.3,
            ),
        )
        parsed = MacroCommentary.model_validate_json(response.text)
        return {"model": model_name, **parsed.model_dump()}
    except Exception as exc:
        print(f"[WARN] Gemini解説生成に失敗（数値データは保存）: {exc}")
        return None


def upsert_history_csv(snapshot_date: str, metrics: dict, regime: dict, alerts: list[dict]) -> None:
    csv_path = DATA_DIR / "history.csv"
    fieldnames = [
        "snapshot_date",
        "us10",
        "jp10",
        "spread_10y",
        "us2",
        "t10y2y",
        "dff",
        "t10yie",
        "real_10y_approx",
        "vix",
        "usdjpy_fred",
        "regime_id",
        "divergence_codes",
    ]
    rows: dict[str, dict] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows[r["snapshot_date"]] = r

    def val(key: str):
        obj = metrics.get(key)
        return "" if not obj else obj["value"]

    rows[snapshot_date] = {
        "snapshot_date": snapshot_date,
        "us10": val("us10"),
        "jp10": val("jp10"),
        "spread_10y": val("spread_10y"),
        "us2": val("us2"),
        "t10y2y": val("t10y2y"),
        "dff": val("dff"),
        "t10yie": val("t10yie"),
        "real_10y_approx": val("real_10y_approx"),
        "vix": val("vix"),
        "usdjpy_fred": val("usdjpy_fred"),
        "regime_id": regime["id"],
        "divergence_codes": "|".join(a["code"] for a in alerts),
    }

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(rows.keys()):
            writer.writerow(rows[key])


def main() -> None:
    fred_key = os.getenv("FRED_API_KEY")
    if not fred_key:
        raise RuntimeError("環境変数 FRED_API_KEY が設定されていません。")

    raw_fred: dict[str, list[tuple[str, float]]] = {}
    for name, (sid, lim) in FRED_SERIES.items():
        try:
            raw_fred[name] = fetch_fred_series(sid, fred_key, lim)
        except Exception as exc:
            print(f"[WARN] FRED取得失敗 ({sid}): {exc}")
            raw_fred[name] = []

    jp10_series = fetch_jgb10_merged(keep_last=120)
    spread_series = build_aligned_diff_series(raw_fred["us10"], jp10_series, digits=3)
    real_approx_series = build_aligned_diff_series(raw_fred["us10"], raw_fred["t10yie"], digits=3)

    metrics = {
        "us10": summarize_series(raw_fred["us10"]),
        "jp10": summarize_series(jp10_series),
        "spread_10y": summarize_series(spread_series),
        "us2": summarize_series(raw_fred["us2"]),
        "t10y2y": summarize_series(raw_fred["t10y2y"]),
        "dff": summarize_series(raw_fred["dff"]),
        "t10yie": summarize_series(raw_fred["t10yie"]),
        "real_10y_approx": summarize_series(real_approx_series),
        "vix": summarize_series(raw_fred["vix"], digits=2),
        "usdjpy_fred": summarize_series(raw_fred["usdjpy_fred"], digits=2),
    }

    # 四半期MMF（FREDの単位は百万ドル → 兆ドルへ換算）
    mmf_latest = None
    if raw_fred["us_mmf"]:
        d, v_million = raw_fred["us_mmf"][-1]
        mmf_latest = {"date": d, "value_trillion_usd": round(v_million / 1_000_000, 2)}

    market = {k: fetch_yfinance_summary(sym) for k, sym in YF_TICKERS.items()}
    alerts = detect_divergences(metrics, market)
    regime = estimate_regime_hint(metrics)

    now_jst = datetime.now(JST)
    snapshot_date = now_jst.strftime("%Y-%m-%d")

    payload_for_ai = {
        "snapshot_date_jst": snapshot_date,
        "metrics_pct_or_yen": metrics,
        "us_mmf_quarterly": mmf_latest,
        "market_reference_yf": market,
        "regime_hint": regime,
        "divergence_alerts": alerts,
    }
    ai_commentary = generate_commentary(payload_for_ai)

    output = {
        "updated_at_jst": now_jst.isoformat(timespec="seconds"),
        "snapshot_date_jst": snapshot_date,
        "metrics": metrics,
        "us_mmf_quarterly": mmf_latest,
        "market": market,
        "regime_hint": regime,
        "divergence_alerts": alerts,
        "recent_chart": {
            "us10": [{"d": d, "v": v} for d, v in raw_fred["us10"][-60:]],
            "jp10": [{"d": d, "v": v} for d, v in jp10_series[-60:]],
            "spread_10y": [{"d": d, "v": v} for d, v in spread_series[-60:]],
            "usdjpy": [{"d": d, "v": v} for d, v in raw_fred["usdjpy_fred"][-60:]],
        },
        "ai_commentary": ai_commentary,
    }

    json_text = json.dumps(output, ensure_ascii=False, indent=2)
    (DATA_DIR / "macro_data.json").write_text(json_text, encoding="utf-8")

    safe_js = json_text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (DATA_DIR / "macro_data.js").write_text(f"window.MACRO_DATA = {safe_js};\n", encoding="utf-8")

    upsert_history_csv(snapshot_date, metrics, regime, alerts)
    print(f"[OK] 更新完了: {snapshot_date} / regime={regime['id']} / alerts={len(alerts)}")


if __name__ == "__main__":
    main()
