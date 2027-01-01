import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- 設定 ---
JST = timezone(timedelta(hours=9))
DATA_FILE = Path("docs/data/articles.json")
GLOSSARY_FILE = Path("docs/data/glossary.json")
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-helium")
USER_AGENT = "SpinGlassDailyBot/1.0 (personal-research-digest)"

ALLOWED_CATEGORIES = [
    "核プローブ・放射化学",
    "スピングラス・物性理論",
    "磁性材料・現象",
    "測定・解析手法",
]


class Section(BaseModel):
    heading: str = Field(description="小見出し（例：1. 測定・現象の背景とポイント）")
    body_markdown: str = Field(
        description="短い段落で読みやすくまとめた解説（Markdown形式。数式はインライン $...$ またはブロック $$...$$ で記述）"
    )


class KeywordItem(BaseModel):
    term: str = Field(description="専門用語や英語表記")
    description: str = Field(description="1行の簡潔な説明")


class EquationTranslation(BaseModel):
    equation: str = Field(
        description="本文中の重要な数式（LaTeX形式、$記号は付けない。例: P(q) \\to \\delta(q)）"
    )
    plain_meaning: str = Field(
        description="その数式が結局なにを言っているのかを数式を使わず日本語で説明（2文程度）"
    )


class BeginnerGuide(BaseModel):
    prerequisite: str = Field(
        description="そもそも何の話か。専門知識がない読者向けの前提知識のおさらい（3〜4文、短い段落分け可）"
    )
    analogy: str = Field(
        description="身近なものにたとえた直感的な説明（3〜4文）"
    )
    equation_translations: List[EquationTranslation] = Field(
        description="標準解説に登場する重要な数式1〜3個を日本語の言葉に翻訳したもの（数式がほぼない実験記事なら概念式1個または空リスト）"
    )
    big_picture: str = Field(
        description="何が新しくすごいのか、放射化学・実験・材料研究の全体像の中でどこに効くのか（3〜4文）"
    )
    deep_dive_tips: List[str] = Field(
        description="理解を深めるための着眼点や、よくある誤解・つまずきポイント（2〜3項目）"
    )


class GlossaryEntry(BaseModel):
    term: str = Field(
        description="辞書の見出し語（日本語の用語名を基本。略称が一般的なら日本語＋略称も可）"
    )
    english: str = Field(
        description="英語表記（不明または該当なしなら空文字）"
    )
    reading: str = Field(
        description="並び替え用のひらがな読み（英字始まりなら小文字表記）"
    )
    aliases: List[str] = Field(
        description="記事本文中でタップ解説に反応させたい表記揺れ・略称（2文字以上の日本語または3文字以上の英語）"
    )
    category: str = Field(
        description="次の4つから必ず1つ選択: 核プローブ・放射化学 / スピングラス・物性理論 / 磁性材料・現象 / 測定・解析手法"
    )
    short: str = Field(
        description="本文タップ時のポップアップに表示するひとこと意味（40〜60文字程度）"
    )
    detail: str = Field(
        description="辞書タブ用の詳しい解説。放射化学や実験の感覚につながる補足も含める（2〜4文）"
    )


class DailyReport(BaseModel):
    theme: str = Field(description="今日のテーマタイトル（30〜45文字程度）")
    source_note: str = Field(
        description="取り上げた論文の著者・誌名・発表年・DOIやarXiv IDなどの出典情報"
    )
    arxiv_url: Optional[str] = Field(
        default=None,
        description="選んだ元論文の url を一字一句そのまま記入（OpenAlexのDOI/URLもここに入れる）。独自テーマの場合はnull",
    )
    arxiv_id: Optional[str] = Field(
        default=None,
        description="選んだ元論文の paper_id を一字一句そのまま記入（重複防止用）。独自テーマの場合はnull",
    )
    summary_3lines: List[str] = Field(
        description="今日の3行まとめ（必ず3要素の箇条書き）"
    )
    sections: List[Section] = Field(
        description="仕組み・数理的構造・測定や実験上のポイントを3〜4セクションに分けた詳細解説"
    )
    keywords: List[KeywordItem] = Field(
        description="論文検索や深掘り用のキーワード3〜5個"
    )
    beginner_guide: BeginnerGuide = Field(
        description="初めて読んだ人向けの「やさしく・深掘り解説」データ"
    )
    glossary_entries: List[GlossaryEntry] = Field(
        description="今日の記事に登場した重要な専門用語4〜7個（既存辞書にある用語でも今回登場した重要語は含めて登場号リンクを増やす）"
    )


def normalize_key(text: str) -> str:
    return re.sub(r"[\s\(\)（）\[\]・\-_]", "", (text or "")).lower()


def is_valid_alias(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 2:
        return False
    if re.fullmatch(r"[A-Za-z0-9\-\s]+", s) and len(s) < 3:
        return False
    return True


def is_arxiv_article(article: dict) -> bool:
    url = (article.get("arxiv_url") or "").lower()
    if "arxiv.org" in url:
        return True
    aid = article.get("arxiv_id") or ""
    return bool(re.match(r"^(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})$", aid))


def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """OpenAlexの転置インデックス形式アブストラクトを通常の英文へ復元"""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_map = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pos_map[pos] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))


def fetch_openalex_papers(
    search_query: str, label: str, since_date: str, max_results: int = 8
) -> list[dict]:
    """OpenAlex APIから放射化学・核プローブ・材料系の査読論文を取得"""
    params = urllib.parse.urlencode(
        {
            "search": search_query,
            "filter": f"has_abstract:true,type:article|review,from_publication_date:{since_date}",
            "sort": "publication_date:desc",
            "per-page": max_results,
            "select": "id,doi,title,publication_date,primary_location,authorships,cited_by_count,abstract_inverted_index",
        }
    )
    url = f"https://api.openalex.org/works?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    papers = []
    try:
        with urllib.request.urlopen(req, timeout=20) as res:
            data = json.loads(res.read().decode("utf-8"))
        for work in data.get("results", []):
            title = " ".join((work.get("title") or "").split())
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            if not title or not abstract:
                continue

            raw_id = work.get("id") or ""
            short_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""
            doi_url = work.get("doi") or ""
            primary_loc = work.get("primary_location") or {}
            landing_url = primary_loc.get("landing_page_url") or ""
            source_info = primary_loc.get("source") or {}
            journal = source_info.get("display_name") or "学術誌（誌名不明）"

            paper_url = doi_url or landing_url or raw_id
            paper_id = short_id or doi_url

            authorships = work.get("authorships") or []
            author_names = [
                (a.get("author") or {}).get("display_name", "")
                for a in authorships
                if (a.get("author") or {}).get("display_name")
            ]
            authors_str = ", ".join(author_names[:4]) + (
                " et al." if len(author_names) > 4 else ""
            )

            papers.append(
                {
                    "source": "OpenAlex",
                    "category": label,
                    "paper_id": paper_id,
                    "url": paper_url,
                    "journal": journal,
                    "title": title,
                    "authors": authors_str,
                    "published": work.get("publication_date") or "",
                    "cited_by_count": work.get("cited_by_count") or 0,
                    "abstract": abstract[:1200],
                }
            )
    except Exception as e:
        print(f"[WARN] OpenAlex取得失敗 ({label}): {e}")
    return papers


def fetch_recent_arxiv_papers(max_results: int = 10) -> list[dict]:
    """arXiv APIからスピングラス・フラストレーション磁性体の新着論文を取得"""
    query = (
        'cat:cond-mat.dis-nn OR '
        '(cat:cond-mat.str-el AND (ti:"spin glass" OR ti:"frustrated" OR ti:"altermagnet" OR ti:"spin liquid"))'
    )
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": max_results,
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    papers = []
    try:
        with urllib.request.urlopen(req, timeout=20) as res:
            root = ET.fromstring(res.read())
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            raw_id = entry.findtext("atom:id", default="", namespaces=ns)
            arxiv_id = raw_id.split("/abs/")[-1].split("v")[0] if "/abs/" in raw_id else ""
            title = " ".join(entry.findtext("atom:title", default="", namespaces=ns).split())
            abstract = " ".join(entry.findtext("atom:summary", default="", namespaces=ns).split())
            authors = [
                a.findtext("atom:name", default="", namespaces=ns)
                for a in entry.findall("atom:author", ns)
            ]
            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            papers.append(
                {
                    "source": "arXiv",
                    "category": "物性物理（理論・実験）",
                    "paper_id": arxiv_id,
                    "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id,
                    "journal": "arXiv preprint",
                    "title": title,
                    "authors": ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else ""),
                    "published": published,
                    "abstract": abstract[:1200],
                }
            )
    except Exception as e:
        print(f"[WARN] arXiv API取得失敗（フォールバックで続行）: {e}")
    return papers


def load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def merge_glossary(
    glossary: list[dict],
    new_entries: list[GlossaryEntry],
    issue_number: int,
    date_str: str,
) -> tuple[list[dict], int, int]:
    """既存辞書と重複判定しつつ新規追加・登場号リンク更新を行う"""
    key_to_item: dict[str, dict] = {}
    existing_ids: set[str] = set()

    for item in glossary:
        if item.get("id"):
            existing_ids.add(item["id"])
        for raw in [item.get("term", ""), item.get("english", ""), *(item.get("aliases") or [])]:
            k = normalize_key(raw)
            if len(k) >= 2:
                key_to_item[k] = item

    added = 0
    updated = 0

    for entry in new_entries:
        term = entry.term.strip()
        if not term:
            continue
        english = entry.english.strip()
        reading = entry.reading.strip() or term.lower()
        category = entry.category.strip()
        if category not in ALLOWED_CATEGORIES:
            category = "スピングラス・物性理論"

        raw_aliases = [term]
        if english:
            raw_aliases.append(english)
        raw_aliases.extend(entry.aliases or [])

        # 重複除去しつつ有効なaliasだけ抽出
        dedup_aliases: list[str] = []
        seen_alias_norm: set[str] = set()
        for a in raw_aliases:
            a_clean = (a or "").strip()
            a_norm = normalize_key(a_clean)
            if is_valid_alias(a_clean) and a_norm not in seen_alias_norm:
                dedup_aliases.add(a_clean) if False else dedup_aliases.append(a_clean)
                seen_alias_norm.add(a_norm)

        # 既存語との照合
        matched = None
        for a in [term, english, *dedup_aliases]:
            k = normalize_key(a)
            if len(k) >= 2 and k in key_to_item:
                matched = key_to_item[k]
                break

        if matched is not None:
            changed = False
            nums = matched.setdefault("issue_numbers", [])
            if issue_number not in nums:
                nums.append(issue_number)
                nums.sort()
                changed = True
            matched["last_seen_date"] = date_str

            cur_aliases = matched.setdefault("aliases", [])
            cur_norms = {normalize_key(x) for x in cur_aliases}
            for a in dedup_aliases:
                if normalize_key(a) not in cur_norms:
                    cur_aliases.append(a)
                    cur_norms.add(normalize_key(a))
                    key_to_item[normalize_key(a)] = matched
            if not matched.get("english") and english:
                matched["english"] = english
            if not matched.get("reading") and reading:
                matched["reading"] = reading
            if changed:
                updated += 1
        else:
            seq = len(glossary) + 1
            while f"g{seq:04d}" in existing_ids:
                seq += 1
            new_id = f"g{seq:04d}"
            existing_ids.add(new_id)

            item = {
                "id": new_id,
                "term": term,
                "english": english,
                "reading": reading,
                "aliases": dedup_aliases,
                "category": category,
                "short": entry.short.strip(),
                "detail": entry.detail.strip(),
                "issue_numbers": [issue_number],
                "first_seen_date": date_str,
                "last_seen_date": date_str,
            }
            glossary.append(item)
            for a in [term, english, *dedup_aliases]:
                k = normalize_key(a)
                if len(k) >= 2:
                    key_to_item[k] = item
            added += 1

    glossary.sort(key=lambda g: (g.get("reading") or g.get("term") or "").lower())
    return glossary, added, updated


def main():
    now_jst = datetime.now(JST)
    today_str = now_jst.strftime("%Y-%m-%d")
    since_date = (now_jst - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

    articles = load_json_list(DATA_FILE)
    glossary = load_json_list(GLOSSARY_FILE)

    # 同日の重複生成を防止
    if any(a.get("date") == today_str for a in articles):
        print(f"[INFO] {today_str} の日報はすでに存在するためスキップします。")
        return

    next_issue = max((int(a.get("issue_number", 0)) for a in articles), default=0) + 1
    past_ids = {a.get("arxiv_id") for a in articles if a.get("arxiv_id")}
    past_urls = {a.get("arxiv_url") for a in articles if a.get("arxiv_url")}
    past_themes = [a.get("theme", "") for a in articles[:30]]
    existing_terms = [g.get("term", "") for g in glossary[:80] if g.get("term")]

    # 1. OpenAlex: 核プローブ・放射化学寄り + 材料・酸化物・ナノ粒子・希土類
    oa_raw = fetch_openalex_papers(
        '"spin glass" AND (Mossbauer OR TDPAC OR "perturbed angular correlation" OR "muon spin" OR hyperfine OR actinide OR uranium)',
        "核プローブ・放射化学",
        since_date,
        max_results=8,
    ) + fetch_openalex_papers(
        '"spin glass" AND (ferrite OR spinel OR nanoparticle OR "coordination polymer" OR lanthanide OR "rare earth")',
        "酸化物・ナノ粒子・化学磁性体",
        since_date,
        max_results=8,
    )

    seen_oa = set()
    oa_candidates = []
    for p in oa_raw:
        pid, purl = p["paper_id"], p["url"]
        if not pid or pid in seen_oa or pid in past_ids or purl in past_urls:
            continue
        seen_oa.add(pid)
        oa_candidates.append(p)

    # 2. arXiv: 物性物理・統計力学・理論・フラストレート磁性体
    arxiv_candidates = [
        p
        for p in fetch_recent_arxiv_papers()
        if p["paper_id"] and p["paper_id"] not in past_ids and p["url"] not in past_urls
    ]

    # 直近号の出典を見て交互バランスをとる
    last_was_arxiv = bool(articles) and is_arxiv_article(articles[0])
    priority_note = (
        "前回は arXiv（物性物理系）だったため、今回は **OpenAlex候補（放射化学・核プローブ・材料/実験系）を優先** して1本選んでください（適切な候補がない場合のみ arXiv を選択）。"
        if last_was_arxiv
        else "前回は OpenAlex（化学・核プローブ・材料系）だったため、今回は **arXiv候補（物性物理・理論・実験）を優先** して1本選んでください（適切な候補がない場合のみ OpenAlex を選択）。"
    )

    oa_text = (
        json.dumps(oa_candidates[:10], ensure_ascii=False, indent=2)
        if oa_candidates
        else "（該当するOpenAlex未紹介候補なし）"
    )
    arxiv_text = (
        json.dumps(arxiv_candidates[:6], ensure_ascii=False, indent=2)
        if arxiv_candidates
        else "（該当するarXiv未紹介候補なし）"
    )

    prompt = f"""
あなたは放射化学・核プローブ分光（メスバウアー分光、TDPAC、μSR等）および物性物理（スピングラス、フラストレート磁性体）に精通した研究者です。
本日（{today_str}・第{next_issue}号）の「スピングラス日報」を1本執筆してください。

## 選定ルール（ハイブリッドB方針）
1. {priority_note}
2. 候補に適切なスピングラス・磁性研究が見当たらない場合は、放射化学・核プローブ・材料またはスピングラス理論の重要な基礎・発展テーマを1つ選んで解説してください（その場合 `arxiv_id` と `arxiv_url` は `null`）。
3. 候補論文を選んだ場合は、その候補の `paper_id` を `arxiv_id` に、`url` を `arxiv_url` に一字一句そのままコピーしてください。
4. 以下の過去テーマとは重複させないでください：
{json.dumps(past_themes, ensure_ascii=False)}

## 執筆スタイル（スマホ縦画面向け）
- 標準解説（`sections`）：読者は放射化学をバックグラウンドに持ち、スピングラス・磁性体に関心のある研究者です。
  - OpenAlex（核プローブ・材料・実験系）の場合：スペクトルの解釈、価数状態や局所構造・粒径・置換元素と磁性の関係、実験上のポイントを踏み込んで解説。
  - arXiv（物性物理・理論系）の場合：仕組み・数理的構造・技術的ポイントを踏み込みつつ、実験・観測との接点も補足。
- やさしく解説（`beginner_guide`）：同じ内容を初めて聞いた人でも納得できるよう、前提知識・身近なたとえ・数式の言葉訳・研究全体での位置づけ・つまずきポイントを噛み砕いて執筆してください。
- 辞書エントリ（`glossary_entries`）：今日の記事に実際に登場する専門用語を4〜7個抽出してください。以下の既存辞書用語が今日の本文に登場していれば、表記を揃えて含めてください（登場号リンクを増やすため）：
{json.dumps(existing_terms, ensure_ascii=False)}
- 1段落は2〜3文で短く区切り、数式は LaTeX 形式（`$...$` / `$$...$$`）で記述してください。
- 存在しない論文・DOI・数値は絶対に捏造しないでください。

## OpenAlex候補（核プローブ・放射化学・材料・実験系）
{oa_text}

## arXiv候補（物性物理・統計力学・理論系）
{arxiv_text}
"""

    client = genai.Client()  # 環境変数 GEMINI_API_KEY を自動参照
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DailyReport,
        ),
    )

    report = DailyReport.model_validate_json(response.text)

    new_entry = {
        "id": today_str,
        "issue_number": next_issue,
        "date": today_str,
        **report.model_dump(exclude={"glossary_entries"}),
    }

    articles.insert(0, new_entry)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)

    glossary, added_terms, updated_terms = merge_glossary(
        glossary, report.glossary_entries, next_issue, today_str
    )
    GLOSSARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with GLOSSARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)

    print(
        f"[SUCCESS] 第{next_issue}号 ({today_str}) を生成しました: "
        f"[{report.arxiv_id or '独自テーマ'}] {report.theme} "
        f"/ 辞書: +{added_terms}件追加, {updated_terms}件リンク更新"
    )


if __name__ == "__main__":
    main()
