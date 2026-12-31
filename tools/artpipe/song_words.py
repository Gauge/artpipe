"""How many of the asked words and lines a song sings, by the recogniser of the audio checks, and which take wins.

The recogniser can miss or mishear single words over loud music, so a count is a lower bound and a few missing
words prove nothing. A whole unheard line, a cut-off final line, or half of the words missing does.
"""
import math
import re

RECOGNISER = "faster-whisper-large-v3-turbo"
MOST = 0.5  # below this share of the words, most of them are missing
SECONDS = (.15, .8)  # on the processor, for each second of one take: 45 to 60 s of song took 13 to 39 s
CONTEXT = 10  # seconds of music on each side of a changed part, for a second opinion
_TAG = re.compile(r"\[[^\]]*\]")
_NO_SPACES = re.compile("([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\u0e00-\u0eff])")  # scripts written without spaces
_RAP = re.compile(r"\b(rap|rapping|spoken|hip[- ]?hop|boom[- ]?bap)\b", re.I)


def words(text):
    """The words of lyrics or of a transcript, without section tags such as [Chorus]."""
    from audioqa import normalize_words
    return [w for w in normalize_words(_NO_SPACES.sub(r" \1 ", _TAG.sub(" ", text or ""))) if w]


def lines(text):
    """[(1-based line number, clean line text, normalized words), ...] for each sung line in lyrics."""
    found = []
    if not isinstance(text, str):
        return found
    for raw in text.splitlines():
        clean = " ".join(_TAG.sub(" ", raw).split()).strip()
        if clean and (line_words := words(clean)):
            found.append((len(found) + 1, clean, line_words))
    return found


def asked(job):
    lyrics = job.get("lyrics")
    return words(lyrics) if isinstance(lyrics, str) else []


def in_order(wanted, heard):
    """How many wanted words are heard, in their order."""
    row = [0] * (len(heard) + 1)
    for word in wanted:
        before = 0
        for i, other in enumerate(heard, 1):
            before, row[i] = row[i], before + 1 if word == other else max(row[i], row[i - 1])
    return row[-1]


def _lcs_line_positions(lyric_lines, heard):
    """Matched 0-based word indices per lyric line, breaking ties toward earlier lines so unsung tails stay empty."""
    tagged = [(idx, pos, w) for idx, (_, _, l_words) in enumerate(lyric_lines) for pos, w in enumerate(l_words)]
    n, m = len(tagged), len(heard)
    positions = [[] for _ in lyric_lines]
    if not n or not m:
        return positions
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        wi = tagged[i][2]
        dp_i, dp_next = dp[i], dp[i + 1]
        for j in range(m - 1, -1, -1):
            dp_i[j] = 1 + dp_next[j + 1] if wi == heard[j] else (dp_next[j] if dp_next[j] >= dp_i[j + 1] else dp_i[j + 1])
    i = j = 0
    while i < n and j < m:
        if tagged[i][2] == heard[j]:
            positions[tagged[i][0]].append(tagged[i][1])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return positions


def analyze_lines(lyrics, heard):
    """(unheard_lines, cut_last_line) for `lyrics` against normalized `heard` words.

    `unheard_lines` is [(line_no, clean_text), ...] for whole lines not heard.
    `cut_last_line` is (line_no, clean_text) when the final lyric line began, at least half its words are
    unheard, and the unheard words lie at its end (at least two trailing words unheard).
    """
    lyric_lines = lines(lyrics)
    if not lyric_lines:
        return [], None
    matched_pos = _lcs_line_positions(lyric_lines, heard)
    unheard = []
    n_heard = len(heard)
    for (no, clean, l_words), pos in zip(lyric_lines, matched_pos):
        m = len(l_words)
        min_ordered = 1 if m <= 3 else max(2, (m + 3) // 4)
        if len(pos) >= min_ordered:
            continue
        if m >= 3 and n_heard:
            win = m + 2
            min_win = max(2, math.ceil(0.5 * m))
            if any(in_order(l_words, heard[p: p + win]) >= min_win for p in range(max(1, n_heard - m + 2))):
                continue
        unheard.append((no, clean))

    cut_last = None
    last_no, last_clean, last_words = lyric_lines[-1]
    last_pos = matched_pos[-1]
    m_last = len(last_words)
    if (last_no, last_clean) not in unheard and m_last >= 3 and last_pos:
        total_unheard = m_last - len(last_pos)
        tail_unheard = (m_last - 1) - last_pos[-1]
        if total_unheard >= m_last / 2 and tail_unheard >= 2 and tail_unheard > total_unheard / 2:
            win = m_last + 2
            full_elsewhere = n_heard and any(
                in_order(last_words, heard[p: p + win]) > m_last / 2 for p in range(max(1, n_heard - m_last + 2))
            )
            if not full_elsewhere:
                cut_last = (last_no, last_clean)
    return unheard, cut_last


def missing_lines(lyrics, heard):
    """[(line_no, clean_text), ...] for whole lyric lines not heard in `heard`."""
    return analyze_lines(lyrics, heard)[0]


def cut_last_line(lyrics, heard):
    """(line_no, clean_text) when the last lyric line started but ended unfinished, else None."""
    return analyze_lines(lyrics, heard)[1]


def installed():
    import audioqa
    return ((audioqa._whisper_model_dir() / "model.bin").is_file()
            and (audioqa._packages_dir() / "faster_whisper/__init__.py").is_file())


def missing_note(job):
    """The warning, for plan and result, that nobody checks the words here."""
    import ways
    if asked(job) and not installed():
        return ways.left_out(job, "The speech recogniser", "the words of this song are not checked",
                             "./art install transcriptalign")


def pacing_note(job):
    """Pre-draw note for plan and doctor when an explicit tempo, line count and seconds clearly do not fit."""
    import acestep
    import model_profiles as profiles
    import music_tempo

    if (job.get("kind") not in ("music", "audio") or not acestep.is_ace(job)
            or acestep.edit_mode(job) != "generate"):
        return None
    wanted = asked(job)
    lyric_lines = lines(job.get("lyrics", ""))
    if len(lyric_lines) < 2 or not wanted:
        return None
    caption = acestep.caption(job)
    parsed = music_tempo.parse_prompt_metas(caption, "")
    bpm = job["bpm"] if "bpm" in job else parsed.get("bpm")
    if not bpm:
        return None
    bpm = float(bpm)
    meter = int(job["beats_per_bar"] if "beats_per_bar" in job else (parsed.get("beats_per_bar") or 4))
    bar_s = meter * 60.0 / bpm
    seconds = float(job.get("seconds", profiles.AUDIO_SECONDS["music"]))
    is_rap = bool(_RAP.search(caption))
    n_lines = len(lyric_lines)
    eff_lines = max(n_lines, math.ceil(len(wanted) / (14 if is_rap else 10)))
    min_bars = (eff_lines + 1) if is_rap else (2 * eff_lines + 1)
    if seconds >= 180.0 or seconds >= min_bars * bar_s - 1e-6:
        return None
    # Allow for up to a 4-bar instrumental intro, 2 bars per sung line, and a 1.5-bar fade-out.
    suggest_bars = (eff_lines + 2) if is_rap else (2 * eff_lines + 5.5)
    suggested = min(180, max(int(math.ceil(seconds)) + 1, int(math.ceil(suggest_bars * bar_s))))
    return (f"{job.get('id', job['kind'])}: {n_lines} lyric lines at {bpm:g} BPM ({bar_s:.1f} s/bar) "
            f"may not fit in {seconds:g} s once a 4-bar intro, phrasing and fade are counted; try seconds: {suggested}.")


def plan_notes(steps):
    """Pre-draw song warnings for ./art plan and ./art doctor."""
    import acestep

    notes = []
    for step in steps or ():
        if step.get("kind") not in ("music", "audio") or not acestep.is_ace(step):
            continue
        mode = acestep.edit_mode(step)
        if mode in ("generate", "repaint", "extend") and (note := missing_note(step)):
            notes.append(note)
        if mode == "generate" and (note := pacing_note(step)):
            notes.append(note)
    return notes


OVERLAP = 3  # seconds shared by adjacent recognition windows


def _looks(samples, rate, language):
    """The ways to listen, best first: the whole piece in the language the model was told to sing in, then parts."""
    yield [samples], language or "en"
    part, step = 15 * rate, (15 - OVERLAP) * rate
    if len(samples) > part:
        yield [samples[at: at + part] for at in range(0, len(samples) - OVERLAP * rate, step)], language or "en"
    if not language:
        yield [samples], None


def check(samples, rate, job):
    """Count heard words in order and detect whole unheard lyric lines or a cut-off last line."""
    if count is not _DEFAULT_COUNT:  # honour unit tests that monkeypatch song_words.count
        return {"words": count(samples, rate, job), "missing_lines": [], "cut_line": None}
    lyrics = job.get("lyrics", "")
    wanted = asked(job)
    best_words = -1
    best_missing = [(no, clean) for no, clean, _ in lines(lyrics)]
    best_cut = None
    for parts, language in _looks(samples, rate, job.get("language")):
        heard = _listen(parts, rate, language)
        w_count = in_order(wanted, heard)
        unheard, cut_last = analyze_lines(lyrics, heard)
        if (-(len(unheard) + bool(cut_last)), w_count) > (-(len(best_missing) + bool(best_cut)), best_words):
            best_words, best_missing, best_cut = w_count, unheard, cut_last
        if best_words >= MOST * len(wanted):
            break
    return {"words": max(0, best_words), "missing_lines": best_missing, "cut_line": best_cut}


def _reach(rows, heard):
    """How many of these lines, from the first on, are over once `heard` was sung: up to the last one heard for half."""
    done = 0
    for i, (row, at) in enumerate(zip(rows, _lcs_line_positions(rows, heard)), 1):
        size = len(row[2])
        if len(at) >= (size if size < 3 else math.ceil(size / 2)):
            done = i
    return done


def _transcript(samples, rate, language):
    import audioqa
    return words(audioqa.transcribe_samples(samples, rate, language=language, device="cpu")["transcript"])


def _heard_between(samples, rate, language, begin, end):
    """The words whose middle lies between these seconds."""
    import audioqa
    said = audioqa.transcribe_samples(samples, rate, language=language, device="cpu")["words"]
    return words(" ".join(w["word"] for w in said if begin <= (w["start"] + w["end"]) / 2 < end))


def _listen(parts, rate, language):
    """Split shared context at its midpoint so one performance cannot count as two choruses."""
    if len(parts) == 1:
        return _transcript(parts[0], rate, language)
    heard = []
    for i, part in enumerate(parts):
        begin = OVERLAP / 2 if i else 0
        end = len(part) / rate - (OVERLAP / 2 if i < len(parts) - 1 else 0)
        heard.extend(_heard_between(part, rate, language, begin, end))
    return heard


def check_edit(source, edited, start, end, rate, job):
    """Check a repaint or an extension only for the words that belong into its samples [start, end). None when none do.

    The lyrics may be those of the whole song. Lines run in order, so a line up to the last one heard before the
    changed part, or from the first one heard after it, is sung outside. The rest are the lines of this part.
    `quiet` is set when a part of a song that nobody sang before has no words now either: that is a solo or an intro,
    and the line may only be misheard elsewhere. It stays a fact without a warning."""
    rows = lines(job.get("lyrics", ""))
    if count is not _DEFAULT_COUNT:  # honour unit tests that monkeypatch song_words.count
        return {"words": count(edited, rate, job), "missing_lines": [], "cut_line": None, "asked": len(asked(job)),
                "lines": [1, len(rows)], "quiet": False}
    looks = [list(_looks(samples, rate, job.get("language")))[:2] if len(samples) >= rate else []
             for samples in (source[:start], source[end:])]
    part = edited[start:end]  # Only the timestamped second opinion can safely use surrounding audio.
    first, last, found, checked = 0, len(rows), None, None
    # Listen outside again only when a line seems to be missing, for it may have been misheard there.
    for look in range(max(1, *map(len, looks))):
        for side, options in enumerate(looks):
            if look < len(options):
                parts, language = options[look]
                heard = _listen(parts, rate, language)
                if side == 0:
                    first = max(first, _reach(rows, heard))
                else:
                    back = [(no, clean, row[::-1]) for no, clean, row in reversed(rows)]
                    last = min(last, len(rows) - _reach(back, heard[::-1]))
        if first >= last:
            return None
        if checked != (first, last):
            checked = (first, last)
            found = check(part, rate, {**job, "lyrics": "\n".join(clean for _, clean, _ in rows[first:last])})
            # Only the end of the piece can cut the last line off.
            if last < len(rows) or end < len(edited):
                found["cut_line"] = None
        wanted = sum(len(row) for _, _, row in rows[first:last])
        if not found["missing_lines"] and not found["cut_line"] and found["words"] >= MOST * wanted:
            break
    else:
        # A short part alone is harder to understand than with the music around it.
        near = max(0, start - CONTEXT * rate)
        sung = _heard_between(edited[near: end + CONTEXT * rate], rate, job.get("language") or "en",
                              (start - near) / rate, (end - near) / rate)
        mine = "\n".join(clean for _, clean, _ in rows[first:last])
        missing, cut = analyze_lines(mine, sung)
        cut = cut if last == len(rows) and end >= len(edited) else None
        better = {"words": in_order(asked({"lyrics": mine}), sung), "missing_lines": missing, "cut_line": cut}
        if (_incomplete_count(better), -better["words"]) < (_incomplete_count(found), -found["words"]):
            found = better
        whole_song = first > 0 or last < len(rows)
        before = source[start:end]
        found["quiet"] = bool(whole_song and len(before) and not found["words"]
                              and len(_transcript(before, rate, job.get("language") or "en")) < max(3, len(before) / rate / 2))
    found["missing_lines"] = [(no + first, clean) for no, clean in found["missing_lines"]]
    if found["cut_line"]:
        found["cut_line"] = (found["cut_line"][0] + first, found["cut_line"][1])
    return {"quiet": False, **found, "asked": wanted, "lines": [first + 1, last]}


def report_edit(found, mode):
    """(facts, warnings) on the words of a repainted or added part, from `check_edit`."""
    facts = {"asked": found["asked"], "heard": found["words"], "lines": found["lines"], "recogniser": RECOGNISER}
    if found["missing_lines"]:
        facts["missing_lines"] = [no for no, _ in found["missing_lines"]]
    if found["cut_line"]:
        facts["cut_line"] = found["cut_line"][0]
    if found["quiet"]:
        return facts, []
    retry = "try another seed or " + ("more seconds" if mode == "extend" else "a longer region")
    where = "added" if mode == "extend" else "repainted"
    notes = []
    if found["words"] < MOST * found["asked"]:
        notes.append(f"Most of the lyrics for the {where} part are missing: {found['words']} of {found['asked']} words "
                     f"were heard there; {retry}.")
    if found["missing_lines"]:
        named = ", ".join(f'line {no} "{text}"' for no, text in found["missing_lines"])
        notes.append(f"Not heard in the {where} part: {named}; {retry}.")
    if found["cut_line"]:
        no, text = found["cut_line"]
        notes.append(f'Line {no} "{text}" was cut off at the end of the {where} part; {retry}.')
    return facts, notes


def count(samples, rate, job):
    """How many of the asked words these samples sing.

    Over music the recogniser sometimes invents one sentence for a whole song. So it listens again, in overlapping
    parts and then in the language it guesses, before most words count as missing."""
    return check(samples, rate, job)["words"]


_DEFAULT_COUNT = count


def _incomplete_count(take):
    return len(take.get("missing_lines") or ()) + (1 if take.get("cut_line") else 0)


def lost(take, takes):
    """Whether this take lost most words, a whole lyric line, or the end of the last line against another take."""
    if take["words"] is None:
        return False
    if take["words"] < MOST * max(t["words"] or 0 for t in takes):
        return True
    if any("missing_lines" in t or "cut_line" in t for t in takes):
        least_incomplete = min(_incomplete_count(t) for t in takes if t["words"] is not None)
        if _incomplete_count(take) > least_incomplete:
            return True
    return False


def pick(takes):
    """The take to deliver. Without counted words the best `score` (key, then ending) wins, the first one on a tie."""
    kept = [t for t in takes if not lost(t, takes)]
    fits = [t for t in kept if t["in_key"]]
    if fits:
        return min(fits, key=lambda t: (_incomplete_count(t), -(t["words"] or 0), t["score"]))
    return min(kept, key=lambda t: (t["score"][0], _incomplete_count(t), -(t["words"] or 0), t["score"][1:]))


def _format_missing_lines(unheard):
    if len(unheard) == 1:
        no, text = unheard[0]
        return f'Line {no} "{text}" was not heard; try more seconds or another seed.'
    joined = ", ".join(f'line {no} "{text}"' for no, text in unheard)
    return f"{joined[:1].upper() + joined[1:]} were not heard; try more seconds or another seed."


def report(chosen, takes, wanted, key_met):
    """(facts, warnings) on the words of the delivered take."""
    facts = {"asked": wanted, "heard": chosen["words"], "recogniser": RECOGNISER}
    if len(takes) > 1:
        facts["heard_by_seed"] = {str(t["seed"]): t["words"] for t in takes}
    chosen_missing = list(chosen.get("missing_lines") or ())
    chosen_cut = chosen.get("cut_line")
    if chosen_missing:
        facts["missing_lines"] = [no for no, _ in chosen_missing]
    if chosen_cut:
        facts["cut_line"] = chosen_cut[0]
    notes = []
    if chosen["words"] < MOST * wanted:
        notes.append(f"Most of the lyrics are missing: {chosen['words']} of {wanted} words were heard. Try another seed"
                     + (" or engine=acestep_base." if chosen["engine"] != "acestep_base" else "."))
    if chosen_missing:
        notes.append(_format_missing_lines(chosen_missing))
    if chosen_cut:
        no, text = chosen_cut
        notes.append(f'Line {no} "{text}" was cut off: the song ended before it was finished; try more seconds or another seed.')
    ended = not chosen["score"][1]
    better = [t for t in takes if lost(t, takes) and t["score"] < chosen["score"]]
    if better and not (key_met and ended):
        wish = "key" if not key_met else "ending"
        b0 = better[0]
        b0_missing = list(b0.get("missing_lines") or ())
        extra_missing = [item for item in b0_missing if item not in set(chosen_missing)]
        if extra_missing and b0["words"] >= MOST * max(t["words"] or 0 for t in takes):
            no, txt = extra_missing[0]
            notes.append(f'Another take had the better {wish} but left out line {no} "{txt}", '
                         f"so this one was kept: the words came before the {wish}.")
        elif b0.get("cut_line") and not chosen_cut and b0["words"] >= MOST * max(t["words"] or 0 for t in takes):
            no, txt = b0["cut_line"]
            notes.append(f'Another take had the better {wish} but cut off line {no} "{txt}" before it was finished, '
                         f"so this one was kept: the words came before the {wish}.")
        else:
            notes.append(f"Another take had the better {wish} but sang only {b0['words']} of {wanted} words, "
                         f"so this one was kept: the words came before the {wish}.")
    return facts, notes
