import json
import os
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
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-helium")


class Section(BaseModel):
    heading: str = Field(description="小見出し（例：1. 現象の背景とポイント）")
    body_markdown: str = Field(
        description="短い段落で読みやすくまとめた解説（Markdown形式。数式はインライン $...$ またはブロック $$...$$ で記述）"
    )


class KeywordItem(BaseModel):
    term: str = Field(description="専門用語や英語表記")
    description: str = Field(description="1行の簡潔な説明")


class DailyReport(BaseModel):
    theme: str = Field(description="今日のテーマタイトル（30〜45文字程度）")
    source_note: str = Field(description="取り上げた論文の著者・arXiv IDや理論の出典情報")
    arxiv_url: Optional[str] = Field(
        default=None, description="元論文のURL（arXiv論文を取り上げた場合）"
    )
    arxiv_id: Optional[str] = Field(
        default=None, description="arXiv ID（例: 2612.12345）。論文でない場合はnull"
    )
    summary_3lines: List[str] = Field(
        description="今日の3行まとめ（必ず3要素の箇条書き）"
    )
    sections: List[Section] = Field(
        description="仕組み・数理的構造・技術的ポイントを3〜4セクションに分けた詳細解説"
    )
    keywords: List[KeywordItem] = Field(
        description="論文検索や深掘り用のキーワード3〜5個"
    )


def fetch_recent_arxiv_papers(max_results: int = 12) -> list[dict]:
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
    req = urllib.request.Request(url, headers={"User-Agent": "SpinGlassDailyBot/1.0"})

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
                    "arxiv_id": arxiv_id,
                    "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id,
                    "title": title,
                    "authors": ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else ""),
                    "published": published,
                    "abstract": abstract[:1200],
                }
            )
    except Exception as e:
        print(f"[WARN] arXiv API取得失敗（フォールバックで続行）: {e}")
    return papers


def load_existing_articles() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    with DATA_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    today_str = datetime.now(JST).strftime("%Y-%m-%d")
    articles = load_existing_articles()

    # 同日の重複生成を防止
    if any(a.get("date") == today_str for a in articles):
        print(f"[INFO] {today_str} の日報はすでに存在するためスキップします。")
        return

    past_ids = {a.get("arxiv_id") for a in articles if a.get("arxiv_id")}
    past_themes = [a.get("theme", "") for a in articles[:30]]

    # arXivから未紹介の論文候補を抽出
    candidates = [p for p in fetch_recent_arxiv_papers() if p["arxiv_id"] not in past_ids]

    candidates_text = (
        json.dumps(candidates[:8], ensure_ascii=False, indent=2)
        if candidates
        else "（新着候補なし：歴史的・理論的に重要なスピングラス／磁性体テーマを1つ選定してください）"
    )

    prompt = f"""
あなたは物性理論（特にスピングラス、フラストレーション磁性体、統計力学）の専門研究者です。
本日（{today_str}）の「スピングラス日報」を1本執筆してください。

## 選定ルール
1. 下の「arXiv新着論文候補」の中に、スピングラス（理論・実験・計算手法）や面白い磁性体現象（量子スピン液体、アルターマグネット、フラストレート磁性体、レプリカ対称性、カオス、非平衡ダイナミクス等）に関する魅力的な論文があれば、その中から最も面白い1本を選んで解説してください。
2. 候補に適切な磁性・スピングラス論文が見当たらない場合（純粋な機械学習論文ばかりの場合など）は、スピングラスや磁性体における発展的・重要な理論や発見を1つ選んで解説してください（その場合 arxiv_id と arxiv_url は null）。
3. 以下の過去テーマとは重複させないでください：
{json.dumps(past_themes, ensure_ascii=False)}

## 執筆スタイル（スマホ縦画面向け）
- 読者はスピングラス分野の研究者です。表面的な紹介ではなく、**仕組み・数理的構造・技術的ポイント**を踏み込んで解説してください。
- 1段落は2〜3文で短く区切り、スマホで読みやすくしてください。
- 数式は LaTeX 形式（インラインは `$...$`、独立行は `$$...$$`）で記述し、スマホ画面で横にはみ出しすぎない簡潔な式を心がけ、物理的・直感的な補足も併記してください。
- 存在しない論文や数値は絶対に捏造しないでください。

## arXiv新着論文候補
{candidates_text}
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
        "issue_number": len(articles) + 1,
        "date": today_str,
        **report.model_dump(),
    }

    articles.insert(0, new_entry)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)

    print(f"[SUCCESS] 第{new_entry['issue_number']}号 ({today_str}) を生成しました: {report.theme}")


if __name__ == "__main__":
    main()
