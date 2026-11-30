"""The 2-minute audio bulletin: an anchor script (LLM) read aloud by OpenAI TTS.

Stage 6 writes `6_script.json`: segments, each tied to a box (or to none).
Stage 7 synthesizes each segment as raw PCM, so every segment's duration is exact.
It joins them with short pauses, encodes one CBR MP3, and writes `7_broadcast.json`
with start/end times. The page uses those times to highlight the box being read.
"""

import asyncio
import json
import re
from pathlib import Path

import lameenc
from openai import AsyncOpenAI

from .summarize import STR, TOOL_KINDS, Summarizer, _schema

SAMPLE_RATE = 24_000          # OpenAI TTS PCM: 24kHz, 16-bit, mono
BYTES_PER_SEC = SAMPLE_RATE * 2
PAUSE = {"open": 0.4, "story": 0.5, "rapid": 0.25, "launches": 0.25, "toolbox": 0.5, "wrap": 0.5, "signoff": 0.0}
KINDS = ["open", "story", "rapid", "launches", "toolbox", "wrap", "signoff"]
WORD_TARGET, WORD_MAX = 240, 265   # measured ~120 wpm → ≈ 2:00 of audio
WRAP_MAX = 30
SEG_MAX = {"story": 45, "rapid": 18, "launches": 18, "toolbox": 42}
N_TOP, N_QUICK = 3, 4
N_TOOLS = 4                        # languages/frameworks/tools/platforms/techniques named in the radar segment

SCRIPT_FORMAT = _schema("bulletin", {
    "segments": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": KINDS},
            "box_id": {"type": "integer"},
            "title": STR,
            "text": STR,
        },
        "required": ["kind", "box_id", "title", "text"],
        "additionalProperties": False,
    }},
})

SCRIPT_PROMPT = f"""You are the anchor of "HN Weekly", a 2-minute spoken news bulletin about last week on Hacker News.
Viewers see a slide with the details while you speak, so say only the essentials, like a TV headline bulletin.
Write the script as segments, in this order:
1. open (box_id -1): ONE line, e.g. "This is HN Weekly, your week on Hacker News in two minutes." ~12 words.
2. story: exactly one per TOP box, in the given order. Exactly two sentences: what happened, then what
   Hacker News thinks (the main reaction or disagreement). ~38 words each.
3. rapid: exactly one per QUICK box, in order (launches included). ONE sentence only (max 15 words): fact plus the HN verdict,
   e.g. "Mistral released Large 4 weights, and HN cheered the open license." ~12 words each.
Never move a box to a different kind of segment, and never cover boxes that are not listed.
4. toolbox (box_id -1): only if TOOLBOX is not empty. The languages, frameworks, tools, platforms and techniques
   engineers kept talking about in the comments. Name EVERY TOOLBOX item, in order, each with the gist of what people
   said about it, e.g. "On the radar: commenters swapped notes on uv replacing pip and poetry, and debated whether
   htmx scales past simple apps." ~35 words. Use only the notes given; do not invent opinions.
5. wrap (box_id -1): the whole week in ONE sentence, drawn from ALL HIGHLIGHTS (not just the stories above).
   Write it like a columnist's verdict: name the two or three concrete themes that ran through many highlights
   (e.g. "software quietly overstepping user consent", "decade-old bugs coming back to bite") and the mood.
   Do not list individual stories, do not repeat the HEADLINE, and avoid vague words like "shifts", "issues",
   "amid", "landscape". Max 25 words. No lead-in: the anchor already says "In one line" before it.
6. signoff (box_id -1): e.g. "That's the week. See you next Monday." ~7 words.
Rules:
- Total about {WORD_TARGET} words. NEVER exceed {WORD_MAX}. Cut adjectives, filler and transitions.
- This is read aloud by a text-to-speech voice. Write for the ear: short sentences, no markdown, no emoji, no URLs,
  no parentheses. Write numbers, money and abbreviations the way they are spoken
  ("five point six billion dollars", "C-V-E", "M6 chip").
- Neutral, crisp radio tone. No hype, and do not invent facts beyond what is given.
- "title" is a 2-5 word on-screen label for the segment (e.g. "Binance loses $5.6B").
- box_id must be one of the ids given, or -1 for open/wrap/signoff."""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("“", '"').replace("”", '"').replace("’", "'")).strip().lower()


def _words(segments) -> int:
    return sum(len(s["text"].split()) for s in segments)


def _story_id(hn_url: str) -> int:
    return int(hn_url.rsplit("=", 1)[1])


VERSION = r"\bv?\d+(?:\.\d+)*\b"


def _tool_key(name: str) -> str:
    """Merge variants: "Claude AI", "Claude (assistant)" -> "claude"; "Solid 2.0" -> "solid". "Claude Code" stays."""
    n = re.sub(r"\(.*?\)", " ", name.lower())
    n = re.sub(r"\b(ai|assistant|app|the)\b|" + VERSION, " ", n)
    return re.sub(r"[^a-z0-9+#]+", "", n)


def _title_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9+#.]+", re.sub(r"\(.*?\)", " ", text.lower()))
            if not re.fullmatch(r"v?\d+(?:\.\d+)*\.?", w) and w not in {".", "ai", "the"}]


def _is_subject(name: str, title: str) -> bool:
    """The post is about the tool itself: its title leads with the name ("Solid 2.0", "Show HN: Zero C# – …")."""
    t = re.sub(r"^(show|launch|ask) hn:\s*", "", title.lower())
    head, tool = _title_words(re.split(r"[:–—|,]| - ", t)[0]), _title_words(name)
    return bool(tool) and head[:len(tool)] == tool


VAGUE = {"largelanguagemodels", "ipo", "ai", "llm", "llms", "aiagents", "agents", "ml", "machinelearning", "cloud",
         "opensource", "software", "internet", "web", "apps", "code", "programming", "chatbots", "aitools",
         "aimodels", ""}
N_CANDIDATES = 40
N_SUBJECTS = 25                    # extra slots for tools whose own post was discussed (a release, a launch)
N_SHOW_HN = 8                      # and, separately, for Show HN projects
N_LINKS = 3                        # source discussions linked per radar item

GROUP_QUOTA = {"spotlight": 2, "talked": 1, "show": 1}   # radar picks per group, N_TOOLS in all

RADAR_FORMAT = _schema("radar", {
    "items": {"type": "array", "items": {
        "type": "object",
        "properties": {"group": {"type": "string", "enum": list(GROUP_QUOTA)}, "name": STR,
                       "kind": {"type": "string", "enum": TOOL_KINDS}, "what": STR, "summary": STR},
        "required": ["group", "name", "kind", "what", "summary"],
        "additionalProperties": False,
    }},
})

RADAR_PROMPT = """You pick the "On the radar" items for a weekly Hacker News bulletin aimed at working engineers:
languages, frameworks, libraries, tools, platforms and techniques worth knowing about this week.
Candidates come in three groups, each with notes on what commenters said:
- SPOTLIGHT: had its own post this week that people discussed (a new version, a launch, a deep dive).
- TALKED ABOUT: came up across several discussions this week.
- SHOW HN: a new project its author launched this week.
From EACH group, return up to 3 picks, best first, with that group's name in "group".
A good pick is something an engineer adopts or evaluates, with something new or substantive in the notes.
Skip:
- anything that is not adopted by engineers: policies, regulation, companies, services for consumers, people,
  news events, hardware commodities, content sites;
- anything that is itself the subject of one of the HEADLINES (the bulletin already reads those);
- well-known staples (Rust, Python, Go, C, React, Linux, Docker, Postgres, Git) unless the notes report something
  new about them this week; general praise of a staple is not news;
- AI chat products and models, unless the notes are about building or coding with them.
what: max 8 words, plainly what it is, plus what is new if it was a release
  (e.g. "Reactive JavaScript UI framework, now with async", "Fast Python package manager").
summary: max 20 words on what people said, both sides if they disagree.
Use only the notes; never invent. Use each candidate's name exactly as given. Fewer picks beat weak ones."""


def radar_candidates(wdir: Path, limit: int = N_CANDIDATES, skip_ids: frozenset = frozenset()) -> list[dict]:
    """Everything commenters named this week, counted once per topic, most-discussed first.

    Tools that were the subject of their own post (a release, a Show HN) get extra slots: they usually have one
    big discussion, so ranking by number of discussions alone would cut them.
    Mentions from skip_ids (the discussions behind the bulletin's headlines) don't count, and AI models are
    left out: the radar is for things engineers build with, not the week's model news.
    """
    stories = {s["id"]: s for day in json.loads((wdir / "1_stories.json").read_text())["days"].values()
               for s in day}
    topic_of = {i: n for n, t in enumerate(json.loads((wdir / "4_topics.json").read_text()))
                for i in t["story_ids"]}
    found: dict[str, dict] = {}
    for f in sorted((wdir / "3_story").glob("*.json")):
        m = json.loads(f.read_text())
        s = stories.get(m["id"])
        if not s or s["id"] in skip_ids:
            continue
        for t in m.get("tools", []):  # older cached summaries have no tools
            k = _tool_key(t["name"])
            if k in VAGUE:
                continue
            e = found.setdefault(k, {"name": t["name"], "kind": t["kind"], "topics": set(), "heat": 0,
                                     "notes": [], "threads": {}, "ai_votes": 0, "votes": 0})
            e["votes"] += 1
            e["ai_votes"] += t["kind"] == "ai model"
            if t["kind"] != "ai model":
                e["kind"] = t["kind"]
            e["topics"].add(topic_of.get(s["id"], s["id"]))
            if s["id"] not in e["threads"]:
                e["heat"] += s["points"] + s["comments"]
                e["threads"][s["id"]] = {"title": s["title"], "show_hn": s.get("is_show_hn", False),
                                         "hn_url": f"https://news.ycombinator.com/item?id={s['id']}",
                                         "heat": s["points"] + s["comments"],
                                         "subject": _is_subject(t["name"], s["title"])}
            e["notes"].append((s["points"] + s["comments"], f"{t['said']} (in: {s['title'][:70]})"))
    # Mentions are tagged one at a time and disagree ("Claude": 15 ai model, 4 tool): judge the name as a whole.
    found = {k: e for k, e in found.items() if e["ai_votes"] * 2 < e["votes"]}
    for e in found.values():
        # Links: posts about the tool itself first, then passing mentions, busiest first.
        e["threads"] = sorted(e["threads"].values(), key=lambda t: (not t["subject"], -t["heat"]))
        own = [t for t in e["threads"] if t["subject"]]
        e["release"] = bool(own)
        e["show_hn"] = bool(own) and own[0]["show_hn"]
        e["subject_heat"] = sum(t["heat"] for t in own)
    ranked = sorted(found.values(), key=lambda e: (-len(e["topics"]), -e["heat"]))
    top = ranked[:limit]
    for e in ranked:
        e["broad"] = False
    for e in top:
        e["broad"] = True  # prominent across many threads: "talked about", not "spotlight"
    rest = sorted((e for e in ranked[limit:] if e["release"]), key=lambda e: -e["subject_heat"])
    top += [e for e in rest if not e["show_hn"]][:N_SUBJECTS] + [e for e in rest if e["show_hn"]][:N_SHOW_HN]
    return [{"name": e["name"], "kind": e["kind"], "topics": len(e["topics"]), "heat": e["heat"],
             "release": e["release"], "show_hn": e["show_hn"], "broad": e["broad"],
             "notes": [x for _, x in sorted(e["notes"], reverse=True)[:6]],
             "threads": e["threads"]} for e in top]


def _group(c: dict) -> str:
    return "show" if c["show_hn"] else "talked" if c["broad"] else "spotlight"


def _in_headline(name: str, titles: list[str]) -> bool:
    tool = _title_words(name)
    return any(tool == w[i:i + len(tool)] for w in map(_title_words, titles) for i in range(len(w)))


async def pick_radar(llm: Summarizer, wdir: Path, headlines: list[str], titles: list[str],
                     skip_ids: frozenset = frozenset()) -> list[dict]:
    """Ask the model to rank candidates within each group, then take GROUP_QUOTA from each (backfilling).

    Anything named in a headline title is dropped first: the bulletin already covers it.
    """
    p = wdir / "6_radar.json"
    if p.exists():
        return json.loads(p.read_text())
    cands = [c for c in radar_candidates(wdir, skip_ids=skip_ids) if not _in_headline(c["name"], titles)]
    if not cands:
        return []
    by_key = {_tool_key(c["name"]): c for c in cands}
    titles = {"spotlight": "SPOTLIGHT", "talked": "TALKED ABOUT", "show": "SHOW HN"}
    user = "\n\n".join(
        f"{titles[g]}:\n" + "\n".join(
            f"- {c['name']} ({c['kind']}, {len(c['threads'])} discussion{'s' if len(c['threads']) > 1 else ''}):"
            "\n    " + "\n    ".join(c["notes"]) for c in cands if _group(c) == g)
        for g in GROUP_QUOTA) + "\n\nHEADLINES:\n" + "\n".join(f"- {h}" for h in headlines)
    ranked: dict[str, list] = {g: [] for g in GROUP_QUOTA}
    seen = set()
    for it in (await llm._call(RADAR_PROMPT, user, RADAR_FORMAT))["items"]:
        k = _tool_key(it["name"])
        c = by_key.get(k)
        if c and k not in seen:  # only real candidates, once each, in the group they really belong to
            seen.add(k)
            ranked[_group(c)].append((c, it))
    picks = [x for g, q in GROUP_QUOTA.items() for x in ranked[g][:q]]
    spare = [x for g, q in GROUP_QUOTA.items() for x in ranked[g][q:] if g != "show"]
    picks += spare[:N_TOOLS - len(picks)]  # a thin group's slot goes to the next best spotlight/talked pick
    order = {g: i for i, g in enumerate(GROUP_QUOTA)}
    picks.sort(key=lambda x: order[_group(x[0])])
    clean = lambda x: re.sub(r"^\s*\[(show hn|release)\]\s*", "", x, flags=re.I)
    out = [{"name": c["name"], "kind": it["kind"], "what": clean(it["what"]), "summary": clean(it["summary"]),
            "show_hn": c["show_hn"], "n_threads": len(c["threads"]),
            "threads": [{"title": t["title"], "hn_url": t["hn_url"]} for t in c["threads"][:N_LINKS]]}
           for c, it in picks]
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def build_inputs(digest: dict, wdir: Path, tools: list[dict]) -> tuple[str, dict[str, list[int]]]:
    """Prompt input: top and quick boxes to read, plus every highlight for the one-line wrap."""
    topics = json.loads((wdir / "4_topics.json").read_text())
    topic_of = {i: t for t in topics for i in t["story_ids"]}
    boxes = sorted((b for s in digest["sections"] for b in s["boxes"]), key=lambda b: b["id"])

    def describe(b):
        t = topic_of[_story_id(b["hn_url"])]
        return (f"[box {b['id']}] {b['title']} (section: {b['section']}, mood: {b['mood']})\n"
                f"  what: {t['gist']}\n  hn: {t['pulse']}")

    top, rapid = boxes[:N_TOP], boxes[N_TOP:N_TOP + N_QUICK]
    highlights = [f"- {b['title']} ({b['section']}, {b['mood']}): {b['gist']}" for b in boxes]
    toolbox = [f"- {t['name']} ({t['kind']}; {t.get('what', '')}): {t['summary']}" for t in tools]

    prompt = (f"WEEK: {digest['range']}\nHEADLINE: {digest['headline']}\n\n"
              "TOP:\n" + "\n".join(map(describe, top)) +
              "\n\nQUICK:\n" + "\n".join(map(describe, rapid)) +
              "\n\nTOOLBOX:\n" + ("\n".join(toolbox) or "(empty)") +
              "\n\nALL HIGHLIGHTS:\n" + "\n".join(highlights))
    rundown = {"story": [b["id"] for b in top], "rapid": [b["id"] for b in rapid],
               "launches": [], "toolbox": [-1] if tools else [], "wrap": [-1]}
    return prompt, rundown


def problems(segments: list[dict], rundown: dict[str, list[int]]) -> list[str]:
    """Human-readable issues to feed back to the model for one retry."""
    out = []
    if (w := _words(segments)) > WORD_MAX:
        out.append(f"It is {w} words; the hard limit is {WORD_MAX}. Aim for {WORD_TARGET}.")
    for kind, ids in rundown.items():
        got = [s["box_id"] for s in segments if s["kind"] == kind]
        if got != ids:
            out.append(f"'{kind}' segments must cover exactly boxes {ids} in that order; you gave {got}.")
    for s in segments:
        if (cap := SEG_MAX.get(s["kind"])) and len(s["text"].split()) > cap:
            out.append(f"The {s['kind']} segment '{s['title']}' is {len(s['text'].split())} words; max {cap}.")
        if s["kind"] == "wrap" and len(s["text"].split()) > WRAP_MAX:
            out.append(f"The wrap is {len(s['text'].split())} words; keep it to one sentence of at most 25.")
    return out


def validate_script(segments: list[dict], digest: dict) -> list[dict]:
    valid_ids = {b["id"] for s in digest["sections"] for b in s["boxes"]}
    out = []
    for s in segments:
        if not s["text"].strip():
            continue
        if s["box_id"] not in valid_ids or s["kind"] == "wrap":
            s["box_id"] = -1
        if s["kind"] == "wrap":
            s["text"] = re.sub(r"^\s*in one line\W*", "", s["text"], flags=re.I)
        out.append(s)
    return out


async def write_script(llm: Summarizer, digest: dict, wdir: Path) -> list[dict]:
    read = sorted((b for s in digest["sections"] for b in s["boxes"]), key=lambda b: b["id"])[:N_TOP + N_QUICK]
    topics = json.loads((wdir / "4_topics.json").read_text())
    topic_of = {i: t for t in topics for i in t["story_ids"]}
    skip = frozenset(i for b in read for i in topic_of[_story_id(b["hn_url"])]["story_ids"])
    tools = await pick_radar(llm, wdir, [f"{b['title']}: {b['gist']}" for b in read], [b["title"] for b in read], skip)
    prompt, rundown = build_inputs(digest, wdir, tools)
    segs = (await llm._call(SCRIPT_PROMPT, prompt, SCRIPT_FORMAT))["segments"]
    if issues := problems(segs, rundown):
        print("  script retry:", "; ".join(issues), flush=True)
        segs = (await llm._call(
            SCRIPT_PROMPT, prompt + "\n\nYOUR PREVIOUS DRAFT:\n" + json.dumps(segs, ensure_ascii=False) +
            "\n\nFix these problems and return the full corrected script:\n- " + "\n- ".join(issues),
            SCRIPT_FORMAT))["segments"]
    segs = validate_script(segs, digest)
    for s in segs:  # the slide lists the tools behind the spoken line
        if s["kind"] == "toolbox":
            s["items"] = [dict(t) for t in tools]
    return segs


async def synthesize(cfg, segments: list[dict]) -> list[bytes]:
    client = AsyncOpenAI(api_key=cfg.api_key, max_retries=5)
    sem = asyncio.Semaphore(4)

    async def one(seg):
        async with sem:
            r = await client.audio.speech.create(
                model=cfg.tts_model, voice=cfg.tts_voice,
                input=("In one line: " + seg["text"]) if seg["kind"] == "wrap" else seg["text"],
                instructions=cfg.tts_style, response_format="pcm")
            pcm = r.content
            return pcm[: len(pcm) // 2 * 2]  # whole 16-bit samples only
    return await asyncio.gather(*(one(s) for s in segments))


def encode_mp3(pcm: bytes) -> bytes:
    enc = lameenc.Encoder()
    enc.set_bit_rate(64)
    enc.set_in_sample_rate(SAMPLE_RATE)
    enc.set_channels(1)
    enc.set_quality(2)
    return bytes(enc.encode(pcm) + enc.flush())


def load_broadcast(bpath: Path, wdir: Path) -> dict:
    return json.loads(bpath.read_text())


async def stage_broadcast(cfg, llm: Summarizer, digest: dict, week: str, wdir: Path, log) -> dict | None:
    audio_rel = f"audio/{week}.mp3"
    audio_path = cfg.output_dir / audio_rel
    bpath = wdir / "7_broadcast.json"
    if bpath.exists() and audio_path.exists():
        return load_broadcast(bpath, wdir)

    spath = wdir / "6_script.json"
    if spath.exists():
        segments = json.loads(spath.read_text())
    else:
        log("Writing the anchor script…")
        segments = await write_script(llm, digest, wdir)
        spath.write_text(json.dumps(segments, ensure_ascii=False, indent=2))
    log(f"  script: {len(segments)} segments, {_words(segments)} words")

    log(f"Recording audio ({cfg.tts_voice})…")
    clips = await synthesize(cfg, segments)
    pcm, t, timeline = bytearray(), 0.0, []
    for seg, clip in zip(segments, clips):
        dur = len(clip) / BYTES_PER_SEC
        timeline.append({"kind": seg["kind"], "box_id": seg["box_id"], "title": seg["title"],
                         "text": seg["text"], "start": round(t, 2), "end": round(t + dur, 2),
                         **({"items": seg["items"]} if "items" in seg else {})})
        pause = PAUSE.get(seg["kind"], 0.4)
        pcm += clip + bytes(int(pause * SAMPLE_RATE) * 2)
        t += dur + pause

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(encode_mp3(bytes(pcm)))
    broadcast = {"audio": audio_rel, "duration": round(t, 1), "voice": cfg.tts_voice, "segments": timeline}
    bpath.write_text(json.dumps(broadcast, ensure_ascii=False, indent=2))
    log(f"  audio: {int(t // 60)}:{int(t % 60):02d}, {audio_path.stat().st_size / 1e6:.1f} MB → {audio_path}")
    return broadcast
