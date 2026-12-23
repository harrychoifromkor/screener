"""
수급 스크리너 데이터 수집 → site/ 폴더에 저장 → GitHub에 자동 업로드

실행 (프로젝트 폴더, 가상환경 켠 상태)
  python collect.py                 # 수집 + 업로드
  python collect.py --no-push       # 수집만 (업로드 안 함)
  python collect.py --end 20261215  # 특정 날짜 기준

필요한 것
  .env 파일에 KRX_ID, KRX_PW
  site/ 폴더가 GitHub 저장소로 연결돼 있어야 업로드됨

만드는 파일
  site/data.json          화면 전체에 쓰는 요약 (시장 합계, 종목별 기간 누적, 업종 흐름)
  site/stocks/<코드>.json  종목 상세 (일별 수급, 주가, EPS·BPS)

받은 원본은 krx_cache/ 에 날짜별로 저장해 두고 재사용하므로, 두 번째 실행부터는 새 날짜만 받습니다.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
try:  # .env 는 pykrx를 불러오기 전에 읽어야 함 (pykrx가 불러올 때 로그인)
    from dotenv import load_dotenv

    load_dotenv(BASE / ".env")
except ImportError:
    pass

# 경로: 내 PC에서는 기본값, GitHub Actions에서는 환경변수로 바꿈
SITE = Path(os.environ.get("SCREENER_SITE") or BASE / "site")
CACHE = Path(os.environ.get("SCREENER_CACHE") or BASE / "krx_cache")
INVESTORS = {"외국인": "외국인", "기관": "기관합계", "연기금": "연기금", "개인": "개인"}
MARKETS = ["KOSPI", "KOSDAQ"]
INDEX_CODES = {"KOSPI": "1001", "KOSDAQ": "2001"}
WINDOWS = [1, 5, 20, 60]
SLEEP = 0.4  # KRX 호출 간격(초) — 줄이지 마세요
TODAY = datetime.now().strftime("%Y%m%d")


def log(msg, end="\n"):
    print(msg, end=end, flush=True)


def cached(key, fn):
    """지난 날짜 결과는 krx_cache/에 저장해 재사용. 오늘 날짜·빈 결과는 저장하지 않음."""
    path = CACHE / f"{key}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    try:
        df = fn()
    except Exception as e:  # 하루치 실패가 전체를 멈추지 않게
        log(f"\n  ! {key} 실패: {e}")
        df = None
    time.sleep(SLEEP)
    day = key.split("_")[1]
    if df is not None and len(df) and day < TODAY:
        df.to_pickle(path)
    return df


WICS_URL = "https://www.wiseindex.com/Index/GetIndexComponets"
WICS_L1 = ["G10", "G15", "G20", "G25", "G30", "G35", "G40", "G45", "G50", "G55"]


def wics_get(dt, code):
    import requests

    r = requests.get(WICS_URL, params={"ceil_yn": 0, "dt": dt, "sec_cd": code},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    return r.json().get("list") or []


def load_wics(days):
    """WICS 중분류 {종목코드: 업종명}. 업종 구성은 자주 바뀌지 않으므로 7일에 한 번만 새로 받음.
    중분류 코드는 대분류(G45 등) 뒤에 05~60을 붙여 차례로 조회해서 있는 것만 씀."""
    path = CACHE / "wics_map.json"
    if path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        if (datetime.now() - datetime.strptime(m["fetched"], "%Y%m%d")).days < 7:
            return m["map"]
    dt = None
    for d in reversed(days[-5:]):  # 와이즈인덱스에 데이터가 있는 가장 최근 날짜
        try:
            if wics_get(d, "G45"):
                dt = d
                break
        except Exception as e:
            log(f"  WICS 접속 실패: {e}")
            return None
    if not dt:
        return None
    l1, l2 = {}, {}
    for i, c in enumerate(WICS_L1, 1):
        log(f"\r[WICS 업종] {c} ({i}/{len(WICS_L1)})   ", end="")
        try:
            for it in wics_get(dt, c):
                l1[it["CMP_CD"]] = it.get("SEC_NM_KOR") or c
        except Exception:
            pass
        time.sleep(0.3)
        for k in range(5, 65, 5):
            try:
                items = wics_get(dt, f"{c}{k:02d}")
            except Exception:
                items = []
            time.sleep(0.3)
            for it in items:
                l2[it["CMP_CD"]] = str(it.get("IDX_NM_KOR", "")).replace("WICS", "").strip()
    log("")
    mp = {t: (l2.get(t) or l1[t]) for t in l1}
    path.write_text(json.dumps({"fetched": datetime.now().strftime("%Y%m%d"), "dt": dt, "map": mp},
                               ensure_ascii=False), encoding="utf-8")
    log(f"WICS {dt} 기준 {len(mp)}종목 · 중분류 {len(set(mp.values()))}개")
    return mp


def load_override():
    """sector_override.csv 를 읽어 [(종목, 업종), ...]. 종목 칸에는 코드나 종목명 아무거나.
    # 으로 시작하는 줄과 첫 줄(머리글)은 무시."""
    path = BASE / "sector_override.csv"
    out = []
    if not path.exists():
        return out
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # 엑셀로 저장하면 cp949(ANSI)가 됨
        text = path.read_text(encoding="cp949")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip().strip('"') for p in line.split(",")]
        if len(parts) >= 2 and parts[0] and parts[1] and parts[1] != "업종":
            out.append((parts[0], parts[1]))
    return out


def resolve_override(rows, sector, names):
    """종목 칸(코드 또는 이름)을 종목코드로 바꿔 업종을 덮어씀. 못 찾은 이름은 비슷한 이름을 알려 줌."""
    import difflib

    norm = lambda x: str(x).replace(" ", "").upper()
    by_name = {}
    for t in sector:
        by_name.setdefault(norm(names.get(t, "")), []).append(t)
    ok, miss = 0, []
    explicit = {k.zfill(6) if k.isdigit() else k for k, _ in rows}
    explicit |= {t for k, _ in rows for t in by_name.get(norm(k), [])}
    for key, sec in rows:
        code = key.zfill(6) if key.isdigit() else key
        if code in sector:
            hit = [code]
        else:
            hit = by_name.get(norm(key), [])
        if len(hit) == 1:
            sector[hit[0]] = sec
            ok += 1
            for t in sector:  # 우선주(끝자리 5·7·9·K 등)는 본주를 따라감 — 우선주를 따로 적으면 그 줄이 우선
                if t[:5] == hit[0][:5] and t != hit[0] and hit[0].endswith("0") and t not in explicit:
                    sector[t] = sec
        else:
            near = difflib.get_close_matches(norm(key), list(by_name), n=3, cutoff=0.6)
            miss.append(f"{key} → " + (f"비슷한 이름: {', '.join(names.get(by_name[x][0], x) for x in near)}" if near else "찾을 수 없음"))
    if rows:
        log(f"업종 직접 지정 {ok}/{len(rows)}종목 적용")
    for m in miss:
        log(f"  ! {m}")


def r1(x):
    """JSON용 반올림 (NaN → None)"""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    v = round(float(x), 1)
    return int(v) if v.is_integer() else v  # 93930.0 → 93930 (파일 크기 절약)


def r1list(arr):
    return [r1(v) for v in arr]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=TODAY, help="기준일 YYYYMMDD (기본 오늘)")
    ap.add_argument("--flow-days", type=int, default=60, help="수급 거래일 수 (기본 60)")
    ap.add_argument("--px-days", type=int, default=250, help="주가·PER/PBR 거래일 수 (기본 250)")
    ap.add_argument("--no-push", action="store_true", help="GitHub 업로드 안 함")
    ap.add_argument("--sector", choices=["wics", "krx"], default="wics", help="업종 분류 (기본 WICS 중분류)")
    a = ap.parse_args()

    CACHE.mkdir(exist_ok=True)
    (SITE / "stocks").mkdir(parents=True, exist_ok=True)
    from pykrx import stock  # 여기서 KRX 로그인

    # ---- 1. 거래일 + 지수 ----
    log("거래일·지수 확인 중…")
    start = (datetime.strptime(a.end, "%Y%m%d") - timedelta(days=int(a.px_days * 1.6) + 30)).strftime("%Y%m%d")
    idx = {}
    for m, code in INDEX_CODES.items():
        df = stock.get_index_ohlcv(start, a.end, code)
        df.index = [d.strftime("%Y%m%d") for d in df.index]
        idx[m] = df["종가"]
        time.sleep(SLEEP)
    all_days = list(idx["KOSPI"].index)

    # ---- 2. 투자자별 순매수 (종목별, 일별) ----
    # 수급은 장 마감 후 확정되므로, 수급이 들어온 마지막 날을 기준일로 삼음
    cand = all_days[-(a.flow_days + 3):]
    if datetime.now().hour < 18:  # 수급은 18시에 확정 → 그 전에는 오늘 날짜를 조회하지 않음
        cand = [d for d in cand if d != TODAY]
    flows = {inv: {} for inv in INVESTORS}
    names, market_of = {}, {}
    for i, d in enumerate(reversed(cand), 1):
        log(f"\r[수급] {d} ({i}/{len(cand)})   ", end="")
        for inv, kname in INVESTORS.items():
            parts = []
            for m in MARKETS:
                df = cached(f"flow_{d}_{m}_{inv}",
                            lambda: stock.get_market_net_purchases_of_equities(d, d, m, kname))
                if df is None or not len(df) or "순매수거래대금" not in df.columns:
                    continue
                parts.append(df["순매수거래대금"] / 1e8)  # 원 → 억원
                names.update(df["종목명"].to_dict())
                for t in df.index:
                    market_of.setdefault(t, m)
            if parts:
                flows[inv][d] = pd.concat(parts)
    log("")
    flow_days = [d for d in cand if d in flows["외국인"]][-a.flow_days:]
    if not flow_days:
        sys.exit("수급 데이터를 하나도 받지 못했습니다. KRX 로그인(.env)과 날짜를 확인해 주세요.")
    asof = flow_days[-1]
    px_days = [d for d in all_days if d <= asof][-a.px_days:]
    log(f"기준일 {asof} · 수급 {flow_days[0]}~ ({len(flow_days)}일) · 주가 {px_days[0]}~ ({len(px_days)}일)")

    # ---- 3. 업종 분류 (기준일) ----
    sector = {}
    for m in MARKETS:
        df = cached(f"sector_{asof}_{m}", lambda: stock.get_market_sector_classifications(asof, m))
        if df is not None and len(df):
            for t, row in df.iterrows():
                sector[t] = str(row.get("업종명", "") or "기타")
                market_of[t] = m
                if "종목명" in df.columns:
                    names[t] = row["종목명"]
    # 업종 이름은 WICS 중분류로 (KRX 분류는 종목 범위를 정하는 데만 사용)
    if a.sector == "wics":
        wics = load_wics(px_days)
        if wics:
            # 우선주(005935 등)는 WICS 목록에 없으면 본주(005930) 업종을 따름
            sector = {t: wics.get(t) or wics.get(t[:5] + "0") or "미분류" for t in sector}
        else:
            log("WICS를 받지 못해 KRX 업종 분류를 그대로 씁니다.")
    # 내가 직접 정한 업종으로 덮어쓰기 (sector_override.csv: 종목코드,업종)
    resolve_override(load_override(), sector, names)

    # ---- 4. 시가총액·종가, EPS·BPS (일별) ----
    caps, closes, eps, bps, vols, tvals = {}, {}, {}, {}, {}, {}
    for i, d in enumerate(reversed(px_days), 1):
        log(f"\r[주가·밸류] {d} ({i}/{len(px_days)})   ", end="")
        c = cached(f"cap_{d}", lambda: stock.get_market_cap(d, market="ALL"))
        if c is not None and len(c):
            caps[d] = c["시가총액"] / 1e8
            closes[d] = c["종가"]
            if "거래량" in c.columns:
                vols[d] = c["거래량"]
            if "거래대금" in c.columns:
                tvals[d] = c["거래대금"] / 1e8  # 원 → 억원
        f = cached(f"fund_{d}", lambda: stock.get_market_fundamental(d, market="ALL"))
        if f is not None and len(f):
            eps[d] = f["EPS"]
            bps[d] = f["BPS"]
    log("")

    # ---- 5. 표로 정리 ----
    universe = sorted(t for t in market_of if t in sector or t in names)
    if sector:  # 업종 분류가 있으면 그 종목만 (ETF·ETN 등 제외)
        universe = sorted(t for t in universe if t in sector)

    def frame(dct, days):
        df = pd.DataFrame({d: dct[d] for d in days if d in dct}).T
        return df.reindex(index=days, columns=universe)

    F = {inv: frame(flows[inv], flow_days).fillna(0.0) for inv in INVESTORS}
    CL = frame(closes, px_days).replace(0, np.nan).ffill()
    CP = frame(caps, px_days).replace(0, np.nan).ffill()
    VO = frame(vols, px_days).fillna(0.0)   # 거래정지일은 0
    TV = frame(tvals, px_days).fillna(0.0)
    EPS = frame(eps, px_days).ffill()
    BPS = frame(bps, px_days).ffill()

    with open(BASE / "종목목록.csv", "w", encoding="utf-8-sig", newline="") as fh:  # 엑셀에서 찾아보기용
        fh.write("종목코드,종목명,시장,업종\r\n")
        for t in universe:
            fh.write(f"{t},{str(names.get(t, t)).replace(',', ' ')},{market_of.get(t, '')},{sector.get(t, '')}\r\n")
    sectors = sorted(set(sector.get(t, "기타") for t in universe))
    sec_id = {s: i for i, s in enumerate(sectors)}
    last_cap = CP.iloc[-1]
    last_px = CL.iloc[-1]

    stocks_out = []
    for t in universe:
        ch = []
        for w in WINDOWS:
            if len(CL) > w and pd.notna(CL[t].iloc[-1 - w]) and CL[t].iloc[-1 - w] > 0:
                ch.append(r1((CL[t].iloc[-1] / CL[t].iloc[-1 - w] - 1) * 100))
            else:
                ch.append(None)
        fl = [[r1(F[inv][t].iloc[-w:].sum()) for w in WINDOWS] for inv in INVESTORS]
        stocks_out.append({
            "c": t, "n": names.get(t, t), "m": MARKETS.index(market_of.get(t, "KOSPI")),
            "s": sec_id[sector.get(t, "기타")], "cap": r1(last_cap.get(t)), "px": r1(last_px.get(t)),
            "ch": ch, "f": fl,
            # 기간 일평균 거래량(주)·거래대금(억원): 1·5·20·60일
            "v": [int(round(VO[t].iloc[-w:].mean())) for w in WINDOWS],
            "tv": [r1(TV[t].iloc[-w:].mean()) for w in WINDOWS],
        })

    # 시장 합계 (종목 합산) · 업종 일별 흐름
    mk_of = pd.Series({t: market_of.get(t, "KOSPI") for t in universe})
    sec_of = pd.Series({t: sector.get(t, "기타") for t in universe})
    mkt = {}
    for m in MARKETS:
        cols = mk_of.index[mk_of == m]
        mkt[m] = {
            "idx": r1list([idx[m].get(d) for d in px_days]),
            "flow": {inv: r1list(F[inv][cols].sum(axis=1).values) for inv in INVESTORS},
        }
    sec = {}
    for key in ["ALL"] + MARKETS:
        cols = mk_of.index if key == "ALL" else mk_of.index[mk_of == key]
        g = {}
        for s in sorted(set(sec_of[cols])):
            members = [c for c in cols if sec_of[c] == s]
            g[str(sec_id[s])] = {inv: r1list(F[inv][members].sum(axis=1).values) for inv in INVESTORS}
        sec[key] = g

    data = {
        "asof": asof, "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "inv": list(INVESTORS), "markets": MARKETS, "windows": WINDOWS,
        "flow_dates": flow_days, "px_dates": px_days, "sectors": sectors,
        "stocks": stocks_out, "mkt": mkt, "sec": sec,
    }
    (SITE / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 종목 상세 파일
    log("종목 상세 파일 쓰는 중…")
    keep = set()
    for t in universe:
        e = EPS[t].values
        b = BPS[t].values
        detail = {
            "f": {inv: r1list(F[inv][t].values) for inv in INVESTORS},
            "px": r1list(CL[t].values),
            "vol": [int(v) for v in VO[t].values],
            "eps": r1list(e) if np.nanmax(np.abs(np.nan_to_num(e))) > 0 else None,
            "bps": r1list(b) if np.nanmax(np.abs(np.nan_to_num(b))) > 0 else None,
        }
        (SITE / "stocks" / f"{t}.json").write_text(json.dumps(detail, separators=(",", ":")), encoding="utf-8")
        keep.add(f"{t}.json")
    for p in (SITE / "stocks").glob("*.json"):  # 상장폐지 등으로 빠진 종목 파일 정리
        if p.name not in keep:
            p.unlink()
    log(f"완료: {len(universe)}종목 · 업종 {len(sectors)}개 → {SITE}")

    if not a.no_push:
        push(asof)


def push(asof):
    if not (SITE / ".git").exists():
        log("site 폴더가 git 저장소가 아니라서 업로드를 건너뜁니다.")
        return
    run = lambda *cmd: subprocess.run(["git", *cmd], cwd=SITE, capture_output=True, text=True)
    run("add", "-A")
    c = run("commit", "-m", f"data {asof}")
    if "nothing to commit" in (c.stdout + c.stderr):
        log("바뀐 데이터가 없어 업로드하지 않았습니다.")
        return
    p = run("push")
    if p.returncode == 0:
        log("GitHub 업로드 완료 (웹 반영까지 1~2분)")
    else:
        log("업로드 실패:\n" + p.stderr)


if __name__ == "__main__":
    main()
