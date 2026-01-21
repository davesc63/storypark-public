from __future__ import annotations

"""
Storypark downloader (single-file, distributable)

Features:
- Prompts for Storypark email/password (password hidden)
- Child discovery + selection: GET /api/v3/users/me -> user.children[]
- Incremental story index refresh (like your LXC version)
- Resume via per-child manifest
- Downloads media with URL preference + fallback:
    - video, story_pdf -> prefer resized_url (often avoids 403)
    - others -> prefer original_url
- Saves story text to:
    - story.md (markdown-ish plain text)
    - story.html (combined HTML blocks)
- Backfills story text for stories already marked complete in manifest

Folders:
- data/  -> story_index_child_<id>.json, download_manifest_child_<id>.json
- downloads/<Child>/<Group>/<YYYY-MM-DD - Title>/...
"""

import getpass
import json
import mimetypes
import os
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


# =============================================================================
# CONFIG
# =============================================================================

BASE_URL = "https://app.storypark.com"
LOGIN_URL = f"{BASE_URL}/users/sign_in"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/143.0.0.0 Safari/537.36"
)

# Output folders (portable)
DATA_DIR = Path("data1")
DOWNLOAD_ROOT = Path("downloads1")

# Story text saving
SAVE_STORY_TEXT = True   # story.md
SAVE_STORY_HTML = True   # story.html  (set False if you only want md)

# Backfill behaviour
BACKFILL_STORY_TEXT_FOR_COMPLETED = True  # if already completed, still create story.md/html if missing
FORCE_REWRITE_STORY_TEXT = False          # overwrite story.md/html even if they exist

# Throttling (tweak if needed)
REQUEST_DELAY_RANGE = (0.01, 0.01)
STORY_PAUSE_EVERY = 500
STORY_PAUSE_RANGE = (1.0, 1.0)

MAX_RETRIES = 3


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass(frozen=True)
class StorySummary:
    id: str
    date: str
    group_name: str
    title: str


@dataclass(frozen=True)
class MediaDownload:
    story_id: str
    group_name: str
    date: str
    title: str
    media_type: str
    chosen_source_url: str
    original_url: str
    resized_url: str
    cdn_url: str
    saved_path: str
    content_type: Optional[str] = None
    file_size: Optional[int] = None


# =============================================================================
# THROTTLING
# =============================================================================

def human_sleep(low: float, high: float) -> None:
    time.sleep(random.uniform(low, high))


def throttle_request() -> None:
    human_sleep(*REQUEST_DELAY_RANGE)


def throttle_story(story_index: int) -> None:
    if STORY_PAUSE_EVERY and story_index % STORY_PAUSE_EVERY == 0:
        human_sleep(*STORY_PAUSE_RANGE)


# =============================================================================
# RETRY
# =============================================================================

def request_with_retry(fn, *, retries: int = MAX_RETRIES):
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == retries:
                raise
            backoff = min(12.0, (2 ** attempt) + random.uniform(0.0, 1.5))
            print(f"    [retry {attempt}/{retries}] {e} -> sleeping {backoff:.1f}s")
            time.sleep(backoff)


# =============================================================================
# LOGIN (Rails CSRF + form POST)
# =============================================================================

def extract_csrf_token(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    tag = soup.find("meta", attrs={"name": "csrf-token"})
    if tag and tag.get("content"):
        return tag["content"]

    inp = soup.find("input", attrs={"name": "authenticity_token"})
    if inp and inp.get("value"):
        return inp["value"]

    raise RuntimeError("CSRF token not found in login page HTML")


def login_storypark(session: requests.Session, email: str, password: str) -> None:
    session.headers.update({
        "user-agent": USER_AGENT,
        "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "accept-language": "en-US,en;q=0.9",
    })

    print("[login] Fetching login page...")
    r = session.get(LOGIN_URL, timeout=30)
    if not r.ok:
        raise RuntimeError(f"Failed to load login page: HTTP {r.status_code}")

    csrf_token = extract_csrf_token(r.text)
    print("[login] CSRF token extracted")

    payload = {
        "authenticity_token": csrf_token,
        "user[email]": email,
        "user[password]": password,
        "user[remember_me]": "1",
    }

    headers = {
        "content-type": "application/x-www-form-urlencoded",
        "origin": BASE_URL,
        "referer": LOGIN_URL,
    }

    print("[login] Posting login form...")
    r2 = session.post(
        LOGIN_URL,
        data=payload,
        headers=headers,
        allow_redirects=False,
        timeout=30,
    )

    if r2.status_code not in (302, 303):
        raise RuntimeError(f"Login failed: HTTP {r2.status_code}\n{r2.text[:800]}")

    if "_session_id" not in session.cookies:
        raise RuntimeError("Login did not produce a session cookie")

    print("✓ Logged in successfully")


def build_session(email: str, password: str) -> requests.Session:
    s = requests.Session()
    login_storypark(s, email, password)

    # switch to API defaults AFTER login
    s.headers.update({
        "user-agent": USER_AGENT,
        "x-requested-with": "XMLHttpRequest",
        "accept-language": "en-US,en;q=0.9",
        "accept": "application/json",
    })
    return s


def get_json(session: requests.Session, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{BASE_URL}{path}"
    r = session.get(url, params=params, timeout=30)
    if not r.ok:
        raise RuntimeError(
            f"HTTP {r.status_code} GET {url}\n"
            f"Response snippet:\n{r.text[:800]}"
        )
    return r.json()


# =============================================================================
# CHILD DISCOVERY + SELECTION
# =============================================================================

def fetch_children(session: requests.Session) -> List[Dict[str, str]]:
    """
    GET /api/v3/users/me -> user.children[]
    Return a simple list of dicts: {id, first_name, display_name}
    """
    me = get_json(session, "/api/v3/users/me")
    kids = me.get("user", {}).get("children", []) or []
    out: List[Dict[str, str]] = []
    for c in kids:
        cid = str(c.get("id", "")).strip()
        if not cid:
            continue
        out.append({
            "id": cid,
            "first_name": str(c.get("first_name", "")).strip(),
            "display_name": str(c.get("display_name", "")).strip(),
        })
    return out


def choose_child(children: List[Dict[str, str]]) -> Dict[str, str]:
    """
    Simple console selection:
      - If only 1 child, auto-select.
      - Else prompt user to choose.
    """
    if not children:
        raise RuntimeError("No children found on this account.")

    if len(children) == 1:
        c = children[0]
        print(f"Only one child found. Auto-selected: {c.get('display_name') or c.get('first_name')} ({c['id']})")
        return c

    print("\nChildren on this account:")
    for i, c in enumerate(children, start=1):
        label = c.get("display_name") or c.get("first_name") or c["id"]
        print(f"  {i}. {label}  -> id={c['id']}")

    while True:
        choice = input("\nSelect child number: ").strip()
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(children):
                return children[idx - 1]
        print("Invalid choice. Try again.")


# =============================================================================
# STORY INDEX (incremental refresh)
# =============================================================================

def stories_endpoint(child_id: str) -> str:
    return f"/api/v3/children/{child_id}/stories"


def fetch_stories_page(session: requests.Session, child_id: str, page_token: Optional[str] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {"sort_by": "updated_at", "story_type": "all"}
    if page_token:
        params["page_token"] = page_token
    throttle_request()
    return request_with_retry(lambda: get_json(session, stories_endpoint(child_id), params=params))


def fetch_all_stories_raw(session: requests.Session, child_id: str) -> List[Dict[str, Any]]:
    all_stories: List[Dict[str, Any]] = []
    next_page_token: Optional[str] = None
    page_num = 0

    while True:
        page_num += 1
        params: Dict[str, Any] = {"sort_by": "updated_at", "story_type": "all"}
        if next_page_token:
            params["page_token"] = next_page_token

        throttle_request()
        data = request_with_retry(lambda: get_json(session, stories_endpoint(child_id), params=params))

        batch = data.get("stories", []) or []
        all_stories.extend(batch)
        print(f"Fetched page {page_num}: {len(batch)} stories (total {len(all_stories)})")

        next_page_token = data.get("next_page_token")
        if not next_page_token:
            break

        if page_num > 1000:
            raise RuntimeError("Aborting: exceeded 1000 pages (pagination loop likely stuck).")

    return all_stories


def parse_story_summaries(stories_raw: List[Dict[str, Any]]) -> List[StorySummary]:
    out: List[StorySummary] = []
    for s in stories_raw:
        story_id = str(s.get("id", "")).strip()
        if not story_id:
            continue
        out.append(StorySummary(
            id=story_id,
            date=str(s.get("date", "")).strip(),
            group_name=str(s.get("group_name", "Unknown Group")).strip(),
            title=str(s.get("title", "Untitled")).strip(),
        ))
    return out


def save_stories_json(stories: List[StorySummary], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(s) for s in stories], indent=2), encoding="utf-8")
    return path


def load_stories_json(path: Path) -> List[StorySummary]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [StorySummary(**item) for item in raw]


def build_or_load_story_index(session: requests.Session, child_id: str, index_path: Path) -> List[StorySummary]:
    existing: List[StorySummary] = load_stories_json(index_path) if index_path.exists() else []
    existing_by_id: Dict[str, StorySummary] = {s.id: s for s in existing}
    existing_ids = set(existing_by_id.keys())

    if not existing:
        print("Index empty — building full index from API…")
        stories_raw = fetch_all_stories_raw(session, child_id)
        fresh = parse_story_summaries(stories_raw)
        save_stories_json(fresh, index_path)
        print(f"Saved story index to {index_path} ({len(fresh)} stories)")
        return fresh

    print("Checking for new stories (incremental)…")
    next_page_token: Optional[str] = None
    page_num = 0
    newly_seen_raw: List[Dict[str, Any]] = []
    found_new = False

    while True:
        page_num += 1
        data = fetch_stories_page(session, child_id, page_token=next_page_token)
        batch = data.get("stories", []) or []

        batch_ids = [str(s.get("id", "")).strip() for s in batch if s.get("id")]
        unknown_ids = [sid for sid in batch_ids if sid and sid not in existing_ids]

        if unknown_ids:
            found_new = True
            unknown_set = set(unknown_ids)
            for s in batch:
                sid = str(s.get("id", "")).strip()
                if sid and sid in unknown_set:
                    newly_seen_raw.append(s)

        print(f"Checked page {page_num}: {len(batch)} stories, new={len(unknown_ids)}")

        if not unknown_ids:
            break

        next_page_token = data.get("next_page_token")
        if not next_page_token:
            break

        if page_num > 200:
            print("Warning: exceeded 200 pages during incremental check; stopping.")
            break

    if not found_new:
        print("No new stories found — using existing index.")
        return existing

    new_summaries = parse_story_summaries(newly_seen_raw)
    for s in new_summaries:
        existing_by_id[s.id] = s

    merged = list(existing_by_id.values())
    merged.sort(key=lambda x: (x.date or "", x.id), reverse=True)

    save_stories_json(merged, index_path)
    print(f"Updated story index saved to {index_path} (+{len(new_summaries)} new, total {len(merged)})")
    return merged


# =============================================================================
# MEDIA + STORY TEXT HELPERS
# =============================================================================

def safe_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[<>:\"/\\|?*\x00-\x1F]", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    name = name.strip(".")
    return name or "file"


def guess_extension(content_type: Optional[str], url: str) -> str:
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        ext = mimetypes.guess_extension(ct)
        if ext:
            if ext == ".jpe":
                return ".jpg"
            if ext == ".qt":
                return ".mov"
            return ext

    path = urlparse(url).path
    base = os.path.basename(path)
    _, ext = os.path.splitext(base)
    return ext or ""


def story_folder_path(child_folder_name: str, group_name: str, date: str, title: str) -> Path:
    folder = (
        DOWNLOAD_ROOT
        / safe_filename(child_folder_name)
        / safe_filename(group_name)
        / safe_filename(f"{date} - {title}")
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def story_text_missing(story_folder: Path) -> bool:
    if FORCE_REWRITE_STORY_TEXT:
        return True
    if SAVE_STORY_TEXT and not (story_folder / "story.md").exists():
        return True
    if SAVE_STORY_HTML and not (story_folder / "story.html").exists():
        return True
    return False


def build_output_path(
    child_folder_name: str,
    group_name: str,
    date: str,
    title: str,
    base_name: str,
    ext: str
) -> Path:
    folder = story_folder_path(child_folder_name, group_name, date, title)
    filename = safe_filename(base_name) + ext
    return folder / filename


def pick_preferred_media_url(media_obj: Dict[str, Any]) -> Optional[str]:
    mtype = str(media_obj.get("type", "")).lower()
    original_url = media_obj.get("original_url")
    resized_url = media_obj.get("resized_url")

    if mtype in ("video", "story_pdf"):
        return resized_url or original_url

    return original_url or resized_url


def normalise_url(u: Optional[str]) -> Optional[str]:
    if not u:
        return None
    if u.startswith("/"):
        return BASE_URL + u
    return u


def resolve_to_cdn_url(session: requests.Session, url: str) -> str:
    r = session.get(url, allow_redirects=False, timeout=30)

    if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
        loc = r.headers.get("location")
        if not loc:
            raise RuntimeError(f"Redirect without Location header: HTTP {r.status_code} {url}")
        return loc

    if r.ok:
        return url

    raise RuntimeError(f"Unexpected response HTTP {r.status_code} for {url}\n{r.text[:300]}")


def tiny_probe_ok(session: requests.Session, url: str) -> Tuple[bool, int, str]:
    try:
        r = session.get(url, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True, timeout=20)
        if r.status_code in (200, 206):
            return True, r.status_code, ""
        snippet = ""
        try:
            snippet = r.text[:300]
        except Exception:
            snippet = ""
        return False, r.status_code, snippet
    except Exception as e:
        return False, 0, str(e)


def download_stream(session: requests.Session, url: str, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"    [skip] {out_path.name}")
        return

    with session.get(url, stream=True, allow_redirects=True, timeout=90) as r:
        if not r.ok:
            snippet = ""
            try:
                snippet = r.text[:300]
            except Exception:
                pass
            raise RuntimeError(f"Download failed HTTP {r.status_code}: {url}\n{snippet}")

        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    print(f"    [ok]   {out_path.name}")


def extract_text_html_blocks(node: Any, out: List[str]) -> None:
    if isinstance(node, dict):
        text_obj = node.get("text")
        if isinstance(text_obj, dict):
            html = text_obj.get("html")
            if isinstance(html, str) and html.strip():
                out.append(html)
        for v in node.values():
            extract_text_html_blocks(v, out)

    elif isinstance(node, list):
        for item in node:
            extract_text_html_blocks(item, out)


def html_to_markdownish_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for br in soup.find_all("br"):
        br.replace_with("\n")

    for p in soup.find_all("p"):
        if p.contents:
            p.append("\n\n")

    text = soup.get_text()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def save_story_text_files(
    story_folder: Path,
    group_name: str,
    date: str,
    title: str,
    story_detail: Dict[str, Any],
) -> None:
    content = story_detail.get("story", {}).get("content")
    if not content:
        return

    html_blocks: List[str] = []
    extract_text_html_blocks(content, html_blocks)
    if not html_blocks:
        return

    combined_html = "\n<hr/>\n".join(html_blocks)

    if SAVE_STORY_HTML:
        html_path = story_folder / "story.html"
        if FORCE_REWRITE_STORY_TEXT or not html_path.exists():
            html_path.write_text(combined_html, encoding="utf-8")

    if SAVE_STORY_TEXT:
        md_path = story_folder / "story.md"
        if FORCE_REWRITE_STORY_TEXT or not md_path.exists():
            parts: List[str] = []
            parts.append(f"# {title}".strip())
            parts.append("")
            parts.append(f"- Date: {date}")
            parts.append(f"- Group: {group_name}")
            parts.append("")
            parts.append("---")
            parts.append("")

            for i, h in enumerate(html_blocks, start=1):
                txt = html_to_markdownish_text(h)
                if not txt:
                    continue
                if len(html_blocks) > 1:
                    parts.append(f"## Text block {i}")
                    parts.append("")
                parts.append(txt)
                parts.append("")

            md = "\n".join(parts).strip() + "\n"
            md_path.write_text(md, encoding="utf-8")


# =============================================================================
# STORY DETAIL + DOWNLOAD
# =============================================================================

def fetch_story_detail(session: requests.Session, story_id: str) -> Dict[str, Any]:
    return get_json(
        session,
        f"/api/v3/stories/{story_id}",
        params={"comments_count": 10, "show_approval_permissions": "true"},
    )


def extract_story_metadata_and_media(story_detail: Dict[str, Any]) -> Tuple[str, str, str, List[Dict[str, Any]]]:
    story = story_detail.get("story", {})
    group_name = str(story.get("group_name", "Unknown Group"))
    date = str(story.get("date", "Unknown Date"))
    title = str(story.get("title", "Untitled"))
    media_list = story.get("media", [])
    if not isinstance(media_list, list):
        media_list = []
    return group_name, date, title, media_list


def get_accessible_cdn_url_with_fallback(session: requests.Session, media_obj: Dict[str, Any]) -> Tuple[str, str]:
    original_url = normalise_url(media_obj.get("original_url"))
    resized_url = normalise_url(media_obj.get("resized_url"))

    preferred = normalise_url(pick_preferred_media_url(media_obj))
    if not preferred:
        raise RuntimeError("Media item has no original_url or resized_url")

    if preferred == resized_url and original_url:
        alt = original_url
    elif preferred == original_url and resized_url:
        alt = resized_url
    else:
        alt = None

    throttle_request()
    cdn_url = request_with_retry(lambda: resolve_to_cdn_url(session, preferred))

    throttle_request()
    ok, code, _ = request_with_retry(lambda: tiny_probe_ok(session, cdn_url))
    if ok:
        return preferred, cdn_url

    if alt:
        print(f"    [warn] preferred URL not accessible (HTTP {code}). Trying fallback...")
        throttle_request()
        cdn_url2 = request_with_retry(lambda: resolve_to_cdn_url(session, alt))
        throttle_request()
        ok2, code2, _ = request_with_retry(lambda: tiny_probe_ok(session, cdn_url2))
        if ok2:
            return alt, cdn_url2
        raise RuntimeError(f"Both preferred and fallback URLs inaccessible (preferred HTTP {code}, fallback HTTP {code2}).")

    raise RuntimeError(f"Chosen URL inaccessible (HTTP {code}).")


def download_story_media(session: requests.Session, story_id: str, child_folder_name: str) -> List[MediaDownload]:
    throttle_request()
    detail = request_with_retry(lambda: fetch_story_detail(session, story_id))

    group_name, date, title, media_list = extract_story_metadata_and_media(detail)
    print(f"  Story meta: {group_name} | {date} | {title}")
    print(f"  Media items: {len(media_list)}")

    story_folder = story_folder_path(child_folder_name, group_name, date, title)

    # Always attempt text save during normal download path (respects FORCE/exists)
    try:
        save_story_text_files(story_folder, group_name, date, title, detail)
        if SAVE_STORY_TEXT:
            print("    [ok]   story.md")
        if SAVE_STORY_HTML:
            print("    [ok]   story.html")
    except Exception as e:
        print(f"    [warn] failed to save story text: {e}")

    downloads: List[MediaDownload] = []
    for idx, m in enumerate(media_list, start=1):
        media_type = str(m.get("type", "media"))
        content_type = m.get("content_type")
        file_size = m.get("file_size") if isinstance(m.get("file_size"), int) else None
        file_name = str(m.get("file_name") or f"media_{idx}")

        chosen_source_url, cdn_url = get_accessible_cdn_url_with_fallback(session, m)

        ext = guess_extension(content_type, cdn_url)
        out_path = build_output_path(child_folder_name, group_name, date, title, file_name, ext)

        print(f"    [{idx}] ({media_type}) {file_name}{ext}")
        throttle_request()
        request_with_retry(lambda: download_stream(session, cdn_url, out_path))

        downloads.append(MediaDownload(
            story_id=story_id,
            group_name=group_name,
            date=date,
            title=title,
            media_type=media_type,
            chosen_source_url=chosen_source_url,
            original_url=str(normalise_url(m.get("original_url")) or ""),
            resized_url=str(normalise_url(m.get("resized_url")) or ""),
            cdn_url=cdn_url,
            saved_path=str(out_path),
            content_type=str(content_type) if content_type else None,
            file_size=file_size
        ))

        throttle_request()

    return downloads


# =============================================================================
# MANIFEST
# =============================================================================

def load_manifest(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"downloaded_story_ids": [], "downloads": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# =============================================================================
# WORKFLOW
# =============================================================================

def run() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    email = input("Storypark Email: ").strip()
    if not email:
        raise RuntimeError("Email is required.")
    password = input("Storypark Password: ")
    if not password:
        raise RuntimeError("Password is required.")

    session = build_session(email, password)

    children = fetch_children(session)
    selected = choose_child(children)

    child_id = selected["id"]
    child_folder_name = selected.get("first_name") or selected.get("display_name") or f"child_{child_id}"
    display_label = selected.get("display_name") or child_folder_name

    index_path = DATA_DIR / f"story_index_child_{child_id}.json"
    manifest_path = DATA_DIR / f"download_manifest_child_{child_id}.json"

    stories = build_or_load_story_index(session, child_id, index_path)

    manifest = load_manifest(manifest_path)
    downloaded_story_ids = set(manifest.get("downloaded_story_ids", []))
    downloads_list = manifest.get("downloads", [])

    total = len(stories)
    print(f"\nSelected child: {display_label} ({child_id})")
    print(f"Download folder root: {(DOWNLOAD_ROOT / safe_filename(child_folder_name)).resolve()}")
    print(f"Ready to process {total} stories.")
    if downloaded_story_ids:
        print(f"Resume enabled: {len(downloaded_story_ids)} stories already marked complete.\n")

    for i, s in enumerate(stories, start=1):
        story_id = s.id
        print(f"\n=== [{i}/{total}] Story {story_id}: {s.title} ({s.date}) ===")

        story_folder = story_folder_path(child_folder_name, s.group_name, s.date, s.title)

        if story_id in downloaded_story_ids:
            if BACKFILL_STORY_TEXT_FOR_COMPLETED and story_text_missing(story_folder):
                print("  [info] already completed (manifest) but story text missing -> backfilling text…")
                try:
                    throttle_request()
                    detail = request_with_retry(lambda: fetch_story_detail(session, story_id))
                    save_story_text_files(story_folder, s.group_name, s.date, s.title, detail)
                    if SAVE_STORY_TEXT:
                        print("    [ok]   story.md")
                    if SAVE_STORY_HTML:
                        print("    [ok]   story.html")
                except Exception as e:
                    print(f"    [warn] failed to backfill story text: {e}")
            else:
                print("  [skip] already completed (manifest)")
            throttle_story(i)
            continue

        try:
            story_downloads = download_story_media(session, story_id, child_folder_name)

            downloaded_story_ids.add(story_id)
            manifest["downloaded_story_ids"] = sorted(downloaded_story_ids)

            for d in story_downloads:
                downloads_list.append(asdict(d))
            manifest["downloads"] = downloads_list

            save_manifest(manifest_path, manifest)
            print(f"  [done] saved progress: {manifest_path}")

        except Exception as e:
            print(f"!! Failed story {story_id}: {e}")
            save_manifest(manifest_path, manifest)

        throttle_story(i)

    print("\n========== ALL DONE ==========")
    print(f"Manifest: {manifest_path.resolve()}")
    print(f"Downloads folder: {DOWNLOAD_ROOT.resolve()}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()
