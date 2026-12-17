# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
#
# tools/mcp/weather.py — MCP server "weather": current conditions and a 3-day outlook (no API key).
# Places in Korea come from the Korea Meteorological Administration's hourly forecast RSS
# (www.weather.go.kr, the neighbourhood forecast "동네예보"); the place name is resolved to the feed's zone code with the same
# site's region list and place search. Places the site does not know (outside Korea) come from
# Open-Meteo, as in qml-router's qml_weather.py: Korean city names are geocoded by their
# romanized name, and the most populous hit is the intended city.

import json
import os
import sys
import urllib.parse
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml_mcp_base import ToolError, http_get, serve  # noqa: E402

WMO = {0: "맑음", 1: "대체로 맑음", 2: "구름 조금", 3: "흐림", 45: "안개", 48: "착빙 안개", 51: "이슬비 약함", 53: "이슬비",
       55: "이슬비 강함", 56: "어는 이슬비", 57: "어는 이슬비 강함", 61: "비 약함", 63: "비", 65: "비 강함", 66: "어는 비",
       67: "어는 비 강함", 71: "눈 약함", 73: "눈", 75: "눈 강함", 77: "싸락눈", 80: "소나기 약함", 81: "소나기", 82: "소나기 강함",
       85: "소낙눈", 86: "소낙눈 강함", 95: "뇌우", 96: "뇌우(우박)", 99: "강한 뇌우(우박)"}
CITY = {"서울": "Seoul", "부산": "Busan", "대구": "Daegu", "인천": "Incheon", "광주": "Gwangju", "대전": "Daejeon", "울산": "Ulsan",
        "세종": "Sejong", "제주": "Jeju", "수원": "Suwon", "성남": "Seongnam", "고양": "Goyang", "용인": "Yongin", "창원": "Changwon",
        "청주": "Cheongju", "전주": "Jeonju", "천안": "Cheonan", "포항": "Pohang", "김해": "Gimhae", "춘천": "Chuncheon",
        "강릉": "Gangneung", "여수": "Yeosu", "목포": "Mokpo", "안동": "Andong"}


def get_json(url):
    body, _, _ = http_get(url, timeout=10, cap=2_000_000)
    return json.loads(body)


KMA = "https://www.weather.go.kr/w/"
L1_SUFFIX = ("특별자치시", "특별자치도", "통합특별시", "특별시", "광역시", "도")
L1_SHORT = {"경남": "경상남", "경북": "경상북", "충남": "충청남", "충북": "충청북"}
# The site lists the districts of the former 광주광역시 under 전남광주통합특별시; the bare city name means
# that city (the dong of its city hall), not 광주시 of 경기도.
ALIAS = {"광주": "치평동", "광주광역시": "치평동"}
KOREAN = {v.lower(): k for k, v in CITY.items()}
_top = None   # the site's first-level regions, read once per process


def base_name(name, more=()):
    """
    in:  name — region or place name; more — further suffixes to drop
    out: the name without its administrative suffix
    """
    for suf in L1_SUFFIX + tuple(more):
        if name.endswith(suf) and len(name) > len(suf) + 1:
            return name[:-len(suf)]
    return name


def kma_feed(zone):
    """
    in:  zone — 10-digit zone code
    out: (region name, announce time, hourly rows as dicts) or None when the site has no feed for the code
    """
    body, _, _ = http_get(KMA + "rss/dfs/hr1-forecast.do?zone=" + zone, timeout=10, cap=400_000)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:   # an unknown code answers with the site's HTML page
        return None
    region, rows = root.findtext(".//item/category") or "", []
    for d in root.iter("data"):
        rows.append({c.tag: (c.text or "").strip() for c in d})
    return (region, root.findtext(".//channel/pubDate") or "", rows) if region and rows else None


def kma_zone(place):
    """
    in:  place — place name in Korea (region, city, district or dong)
    out: (zone codes to try in order, expected first word of the region name) or None when the site does not know the place
    """
    global _top
    key = KOREAN.get(place.lower(), place).replace(" ", "")
    if key not in ALIAS:
        if _top is None:
            try:
                _top = get_json(KMA + "rest/zone/dong.do?type=TOP")
            except Exception:   # the place search below still works without the region list
                _top = []
        want = base_name(key, more=("시",))
        want = L1_SHORT.get(want, want)
        for r in _top:
            if base_name(r.get("name", "")) == want:
                return [r["code"]], r["name"]
    hits = get_json(KMA + "renew2021/rest/main/place-search.do?start=1&limit=10&query=" + urllib.parse.quote(ALIAS.get(key, key)))
    if not hits:
        return None
    hit = hits[0]
    words, code = (hit.get("address") or "").split(), str(hit.get("dongCode") or "")
    if len(code) != 10 or not words:
        return None
    # the name of a city / county / district: its own forecast first, then the first dong found in it
    if key not in ALIAS and len(words) >= 2 and base_name(key, more=("시", "군", "구")) in words[1] and key not in words[-1]:
        return [code[:5] + "00000", code], words[0]
    return [code], words[0]


def kma_forecast(place):
    """
    in:  place — place name
    out: text of current conditions and three days, or None when the place is not in the site's data
    """
    z = kma_zone(place)
    if not z:
        return None
    for code in z[0]:
        f = kma_feed(code)
        if f and f[0].split()[0] == z[1]:   # an unknown code can answer with the feed of another place
            break
    else:
        return None
    region, when, rows = f
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "-999.0") else None
    c = rows[0]
    lines = [f"{region} {c.get('hour', '')}시({when} 발표): {c.get('wfKor', '')}, 기온 {c.get('temp', '')}°C, 습도 {c.get('reh', '')}%, "
             f"강수확률 {c.get('pop', '')}%, 풍속 {round(float(c.get('ws') or 0), 1)}m/s ({c.get('wdKor', '')}풍)"]
    for day, label in ((0, "오늘"), (1, "내일"), (2, "모레")):
        rs = [r for r in rows if r.get("day") == str(day)]
        temps = [t for t in (num(r, "temp") for r in rs) if t is not None]
        if not temps:
            continue
        sky = [r.get("wfKor", "") for r in rs]
        wet = [w for w in sky if "비" in w or "눈" in w or "소나기" in w]
        pops = [p for p in (num(r, "pop") for r in rs) if p is not None]
        main = max(set(sky), key=sky.count)
        if wet and main not in wet:   # some hours of rain or snow in a mostly dry day
            main += ", 한때 " + max(set(wet), key=wet.count)
        lines.append(f"{label}: {main}, 최저 {min(temps)}°C / 최고 {max(temps)}°C, "
                     f"강수확률 {int(max(pops)) if pops else 0}%" + (f" ({rs[0]['hour']}시 이후)" if day == 0 else ""))
    return "\n".join(lines) + "\n(source: 기상청 동네예보 RSS, www.weather.go.kr)"


def world_forecast(place):
    """
    in:  place — city name
    out: text of current conditions and three days from Open-Meteo
    """
    q = CITY.get(place, place)
    g = get_json("https://geocoding-api.open-meteo.com/v1/search?name=" + urllib.parse.quote(q) + "&count=10&language=ko")
    hits = g.get("results") or []
    if not hits:
        raise ToolError(f"place '{place}' not found")
    hit = max(hits, key=lambda r: r.get("population") or 0)
    f = get_json("https://api.open-meteo.com/v1/forecast"
                 f"?latitude={hit['latitude']}&longitude={hit['longitude']}"
                 "&current=temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m"
                 "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days=3&timezone=auto")
    c, d = f.get("current", {}), f.get("daily", {})
    lines = [f"{hit.get('name', place)}({hit.get('admin1', '')}) 현재({c.get('time', '')}): {WMO.get(c.get('weather_code'), '')}, "
             f"기온 {c.get('temperature_2m')}°C (체감 {c.get('apparent_temperature')}°C), 습도 {c.get('relative_humidity_2m')}%, "
             f"강수 {c.get('precipitation')}mm, 풍속 {c.get('wind_speed_10m')}km/h"]
    for i, day in enumerate(d.get("time", [])[:3]):
        lines.append(f"{day}: {WMO.get(d['weather_code'][i], '')}, 최저 {d['temperature_2m_min'][i]}°C / 최고 {d['temperature_2m_max'][i]}°C, "
                     f"강수확률 {d['precipitation_probability_max'][i]}%")
    return "\n".join(lines) + "\n(source: open-meteo.com)"


def forecast(args):
    """
    in:  args — {"place": city name}
    out: current conditions and three days
    """
    place = str(args.get("place") or "서울").strip()[:80]
    return kma_forecast(place) or world_forecast(place)


TOOLS = [({"name": "forecast",
           "description": "Current weather and a 3-day forecast for a city (Korean or English name).",
           "inputSchema": {"type": "object", "properties": {"place": {"type": "string", "description": "city name, e.g. 서울, Busan, Paris"}},
                           "required": ["place"], "additionalProperties": False},
           "annotations": {"readOnlyHint": True, "openWorldHint": True, "idempotentHint": True}}, forecast)]

if __name__ == "__main__":
    serve("qml-weather", "1.0", TOOLS)
