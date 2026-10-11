"""
L3c UNITS -- dates and addresses as whole things, not as formats.

The old rules were lists of shapes, and every new RFQ found an edge of one:

  dates      accepted "Aug 12, 2026" and "08/12/2026" and nothing else, so
             "Aug-12-26" on the Elene package and "June 2026" on the WAC cut
             sheet were both left readable. Meanwhile "08/03/2026" two pages
             away went, because it happened to fit.

  addresses  needed a street suffix from a list and matched at most seven
             words, so "5 Union Square West, 8th Floor, New York NY 10003"
             failed twice over -- "Square West" is not in any suffix list and
             the address is nine words long. What shipped was
             "5 Union Square West, 8th Floor, New" with the tail blacked out.

A unit here is the whole thing from its first token to its last, across line
breaks inside the same block, and the LABEL is never part of it: "ISSUE DATE:"
stays and its value goes, so the factory can still see what the blank was.

These are formats every document uses, not layouts, which is why they
generalise to files nobody has shown us. What does NOT generalise is a list of
street suffixes or month-day orders, so there isn't one.
"""
from __future__ import annotations

import re

MONTH = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
         r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
         r"nov(?:ember)?|dec(?:ember)?")

# Any date a reader would call a date. Separators are whatever the document
# uses: space, hyphen, slash, dot, comma. Years may be two digits or four.
DATE = re.compile(
    rf"""(?<![\w/.-])(?:
        (?:{MONTH})\.?[\s\-./]*\d{{1,2}}(?:st|nd|rd|th)?[\s\-./,]*\d{{2,4}}
      | \d{{1,2}}[\s\-./]*(?:{MONTH})\.?[\s\-./,]*\d{{2,4}}
      | (?:{MONTH})\.?[\s\-./,]*\d{{4}}
      | \d{{1,2}}[/.\-]\d{{1,2}}[/.\-]\d{{2,4}}
      | \d{{4}}[/.\-]\d{{1,2}}[/.\-]\d{{1,2}}
      | \d{{1,2}}[/.\-]\d{{4}}
    )(?![\w/-])""",
    re.I | re.X)

# A postcode ends an address: US ZIP, ZIP+4, Canadian, UK, or a bare 4-6 digit
# international one when a country or state word sits beside it.
# The trailing hyphen matters. These forms print "75238-" where the ZIP+4 was
# left blank, and without it the address never closed: a Dallas street,
# suite and city stayed readable on a factory copy while the supplier's name
# and phone beside them were removed.
POSTCODE = re.compile(
    r"^\(?\d{5}(?:-\d{0,4})?\)?[,.]?$"
    r"|^[A-Z]\d[A-Z][ -]?\d[A-Z]\d[,.]?$"
    r"|^[A-Z]{1,2}\d[A-Z\d]?[ ]?\d[A-Z]{2}[,.]?$", re.I)
STREET_START = re.compile(r"^\d{1,6}[A-Za-z]?$")
UNIT_WORD = re.compile(
    r"^(suite|ste\.?|unit|apt\.?|floor|fl\.?|bldg\.?|building|room|rm\.?|"
    r"#\w*|\d{1,3}(st|nd|rd|th))[,.]?$", re.I)
COUNTRY = re.compile(r"^(usa|u\.s\.a\.?|us|united|states|canada|mexico|uk|"
                     r"england|india|china)[,.]?$", re.I)
STOPWORD = re.compile(r"^(phone|tel|fax|t|p|f|e|email|web|www\.?|attn)[:.]?$", re.I)
MAX_ADDRESS_WORDS = 16


def _has_address_shape(run: list) -> bool:
    """A comma after a word ("Street,", "Houston,") or a state code -- what a postal line has and prose lacks."""
    return any(v.text.strip().endswith(",") for v in run[1:]) or \
        any(STATE.match(v.text.strip()) and v.text.strip().rstrip(",.").isupper() for v in run[1:])


# Lower-case words that belong to real street addresses ("4 rue de la Paix", "Calle de la Luna") and so do
# not count as prose.
ADDRESS_PARTICLES = frozenset(
    "rue de la le les du des del della di da do dos van von der den y e st av ave avenue blvd boul boulevard "
    "chemin calle via strasse str floor suite ste unit".split())


def _reads_as_prose(run: list) -> bool:
    """Three or more plain lower-case words ("approved and labeled products for") make a sentence, not an address."""
    n = 0
    for v in run:
        w = v.text.strip().rstrip(",.;")
        if w.isalpha() and w.islower() and w not in ADDRESS_PARTICLES:
            n += 1
    return n >= 3


def _is_label(t: str) -> bool:
    """A form/list label ending in a colon ("Lighting:", "Corridors:") -- but not a time or a postcode."""
    return len(t) > 2 and t.endswith(":") and t[:-1].replace("-", "").replace("/", "").isalpha()

# A city and state glued into one token: "Dallas.TX", "Orlando:FL",
# "Dallas,TX". The city part starts with a capital and the state code
# is two uppercase letters at the end.
_GLUED_CITY_STATE = re.compile(
    r"^(?P<city>[A-Z][A-Za-z .]{1,24})[,.:]\s*"
    r"(?P<state>[A-Z]{2})(?P<tail>[,.]?\s*\d{5}(?:-\d{4})?)?$")


def find_dates(words: list) -> list[list]:
    """Runs of words that together read as a date. Labels excluded."""
    out = []
    n = len(words)
    i = 0
    while i < n:
        for span in (4, 3, 2, 1):
            if i + span > n:
                continue
            ws = words[i:i + span]
            text = " ".join(w.text for w in ws).strip(" ,;")
            if len(text) < 4:
                continue
            m = DATE.fullmatch(text) or DATE.fullmatch(text.replace(" ", ""))
            if m:
                # Validate year range for numeric dates with 4-digit years
                _yr = re.search(r'\b(\d{4})\b', text)
                if _yr and not (1900 <= int(_yr.group(1)) <= 2099):
                    pass  # Not a valid date year, skip
                else:
                    out.append(ws)
                    i += span
                    break
        else:
            i += 1
    return out


def _same_row_tail(lines: list[list], li: int, h: float) -> tuple[list, int]:
    """Words of the line fragments that continue line `li` on the same printed row, and the next line index.

    5 Oct 2026 (Houston pp25, 31): a line is cut wherever ANY vertical ruling of the page crosses it, and on a
    CAD sheet the drawing's own lines are rulings. "1919 BRIAR OAKS LANE, | HOUSTON, TX 77027" was cut
    between LANE, and HOUSTON, (a 25 px gap), the street never reached its postcode, and the hotel's address
    stayed readable in two title blocks. A fragment that starts within one word-height of the previous one on
    the same row is the same printed line; a real table cell has its rule AND padding between.
    """
    tail: list = []
    last = lines[li][-1] if lines[li] else None
    j = li + 1
    while last is not None and j < len(lines) and lines[j] and len(tail) < 14:
        nxt = lines[j][0]
        same_row = abs((nxt.y0 + nxt.y1) / 2 - (last.y0 + last.y1) / 2) <= h * 0.5
        close = -0.3 * h <= nxt.x0 - last.x1 <= h * 1.0
        if not (same_row and close):
            break
        tail += lines[j]
        last = lines[j][-1]
        j += 1
    return tail, j


def find_addresses(lines: list[list]) -> list[list]:
    """Address units: street number through postcode, across lines in a block.

    Corroboration, not shape alone: a run only counts once a postcode or a
    country word closes it, so "5 Union Square West" on its own does not make
    an address and "120 Volt" never does.
    """
    out = []
    for li, line in enumerate(lines):
        for k, w in enumerate(line):
            if not STREET_START.match(w.text.strip()):
                continue
            run = [w]
            closed = False
            tail, after = _same_row_tail(lines, li, w.y1 - w.y0)
            rest = (line[k + 1:] + tail)[:14]
            skip_next = False
            for m, v in enumerate(rest):
                if skip_next:
                    skip_next = False
                    continue
                t = v.text.strip()
                if STOPWORD.match(t):
                    break
                # 5 Oct 2026 (Houston p8): a "Label:" inside the run means this is a form or list line,
                # not an address ("23 Decorative Lighting: Metal components ...").
                if _is_label(t):
                    run = []
                    break
                run.append(v)
                # A Canadian or UK postcode arrives as two tokens ("M5R 2A5"),
                # so pairs are tested as well as single tokens.
                pair = (t + " " + rest[m + 1].text.strip()) if m + 1 < len(rest) else ""
                if POSTCODE.match(t):
                    closed = True
                    continue
                if pair and POSTCODE.match(pair):
                    run.append(rest[m + 1])
                    skip_next = True
                    closed = True
                    continue
                if (STATE.match(t) and t.rstrip(",.").isupper()
                        and m + 1 < len(rest)
                        and rest[m + 1].text.strip()[:1].isdigit()):
                    run.append(rest[m + 1])
                    closed = True
                    break
                if COUNTRY.match(t):
                    # 5 Oct 2026 (Houston p8): "... products for US" is not a country closing an address.
                    # A country ends an address only after address structure: a comma ("City, ST") or a state.
                    if not _has_address_shape(run[:-1]):
                        run = []
                        break
                    closed = True
                    # "United States" is two words; take the second.
                    if m + 1 < len(rest) and COUNTRY.match(rest[m + 1].text.strip()):
                        run.append(rest[m + 1])
                    break
            # Keep walking into the next lines of the same block: the city,
            # state and postcode usually sit below the street.
            j = after
            while run and not closed and j < len(lines) and j - after < 3:
                nxt = lines[j]
                if not nxt:
                    break
                same_col = abs(nxt[0].x0 - line[0].x0) < (w.y1 - w.y0) * 6
                if not same_col:
                    break
                # A line that starts with its own number is the next item of a numbered list (or another
                # street), never the city/state/postcode line of this address.
                if STREET_START.match(nxt[0].text.strip()):
                    break
                for v in nxt[:12]:
                    t = v.text.strip()
                    if STOPWORD.match(t):
                        break
                    if _is_label(t):
                        run = []
                        break
                    run.append(v)
                    if COUNTRY.match(t) and not POSTCODE.match(t) and not _has_address_shape(run[:-1]):
                        run = []
                        break
                    if POSTCODE.match(t) or COUNTRY.match(t):
                        closed = True
                        if not COUNTRY.match(t):
                            continue
                        break
                j += 1
            # A real address is short: "5 Union Square West, 8th Floor, New York NY 10003" is 9 words,
            # "144 NORTH RD, STE 3400 SUDBURY, MA 01776" is 8. A 39-word run that happens to end in "US"
            # ("... products for US") is prose.
            if closed and 3 <= len(run) <= MAX_ADDRESS_WORDS and not _reads_as_prose(run):
                out.append(run)
    # A street number inside an address ("Suite 400") starts a second, shorter
    # run. Keep only runs that no longer run contains.
    out.sort(key=len, reverse=True)
    kept: list[list] = []
    for run in out:
        ids = {w.idx for w in run}
        if any(ids <= {w.idx for w in k} for k in kept):
            continue
        kept.append(run)
    return kept


# A place line with no street number: "New York, NY United States",
# "NAPA VALLEY, CALIFORNIA", "INDIANAPOLIS, INDIANA". It sits under a vendor
# or manufacturer block whose name has already gone, and on its own it still
# tells a factory which city and state the job is in -- which, with the
# fixture, is often enough to find the property.
STATE = re.compile(
    r"^(a[klrz]|c[aot]|de|fl|ga|hi|i[adln]|k[sy]|la|m[adeinost]|n[cdehjmvy]|"
    r"o[hkr]|pa|ri|s[cd]|t[nx]|ut|v[at]|w[aivy]|dc|"
    r"ab|bc|mb|nb|nl|ns|nt|nu|on|pe|qc|sk|yt)[,.]?$", re.I)
STATE_NAME = re.compile(
    r"^(alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
    r"delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|"
    r"kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    r"mississippi|missouri|montana|nebraska|nevada|ohio|oklahoma|oregon|"
    r"pennsylvania|tennessee|texas|utah|vermont|virginia|washington|"
    r"wisconsin|wyoming|ontario|quebec|alberta|manitoba)[,.]?$", re.I)


# 8 Oct 2026 (Hotel Vin): "DESIGNER, IN" was matched as city=DESIGNER,
# state=IN (Indiana). These form/spec words are never city names.
_NOT_A_CITY = frozenset(
    "designer designers design finish finishes material materials lamp lamps "
    "lighting fixture fixtures type style model catalog catalogue voltage "
    "dimmer dimming switch switching wattage quantity size color colour "
    "mounting installation certification listing weight diameter height "
    "width depth overall shade diffuser canopy cord product item area "
    "location description note notes instruction instructions specification "
    "schedule drawing reference sample samples approval submittal "
    "special custom standard general".split()
)


def find_localities(lines: list[list]) -> list[list]:
    """City and state lines, with or without a country after them.

    Deliberately narrow: the line must hold a comma followed by a state or
    province, and must not be a specification value (those are protected
    before anything is painted anyway). "MEETING ROOMS (MTG)" and
    "BURNISHED BRASS" cannot match; "New York, NY United States" does.
    """
    out = []
    for line in lines:
        for i, w in enumerate(line):
            t = w.text.strip()
            # A city precedes its state, separated by a comma, period or colon.
            # Comma is the normal form ("Dallas, TX"); a period or colon appears
            # on crowded title blocks and CAD labels ("Dallas.TX", "City:CA").
            if not (t.endswith(",") or t.endswith(".") or t.endswith(":")):
                continue
            nxt = line[i + 1] if i + 1 < len(line) else None
            if nxt is None:
                continue
            nt = nxt.text.strip()
            # Case matters. A two-letter state code is written in capitals;
            # the lower-case word "or" in "imperfections, or dents" is not
            # Oregon, and matching it would black out ordinary prose.
            core = nt.rstrip(",.")
            if STATE.match(nt):
                if not core.isupper():
                    continue
            elif STATE_NAME.match(nt):
                if not (core.isupper() or core[:1].isupper()):
                    continue
            else:
                continue
            if not (w.text.strip()[:1].isupper() or w.text.strip()[:1].isdigit()):
                continue                       # the city must read like a name
            # 8 Oct 2026 (Hotel Vin): the word before the comma must not be a
            # spec/form word.  "DESIGNER, IN" is not Designer, Indiana.
            city_word = t.rstrip(",.:").strip().lower()
            if city_word in _NOT_A_CITY:
                continue
            # What FOLLOWS the state settles it. A real place line ends there,
            # or continues with a postcode or a country. In prose the state
            # code is just a word: "...SILICONE, OR SECURITY MOUNTING..." read
            # as Oregon and blacked out half a sentence of instructions.
            # A punctuation-separated LIST is not a place: "SCREWS, PLUGS,
            # SILICONE, OR" ends in what looks like Oregon. If the word
            # before the city also ends in a comma/period/colon, this is a
            # list, not a city-state pair.
            if i > 0:
                prev_end = line[i - 1].text.strip()[-1:] if line[i - 1].text.strip() else ""
                if prev_end in (",", ".", ":"):
                    continue
            after = line[i + 2:i + 3]
            # Line length is the honest signal. A caption or a title-block
            # line is short: "San Diego/Del Mar, CA - Facility ID SANMD" is a
            # place however it continues, and demanding a postcode after the
            # state left that property's location readable. A sentence is
            # long, and there a state code is just a word -- which is how
            # "SILICONE, OR SECURITY MOUNTING" became a place.
            if len(line) > 8:
                nxt2 = after[0].text.strip() if after else ""
                if not (nxt2 and (POSTCODE.match(nxt2) or COUNTRY.match(nxt2)
                                  or POSTCODE.match(nxt2.rstrip(",.")))):
                    continue
            start = i
            # A city is one or two words, not a run of capitals. Scanning
            # back through an upper-case sentence is how a whole instruction
            # line ended up inside a "place name".
            floor_ = max(0, i - 2)
            while start > floor_:
                prev = line[start - 1].text.strip()
                if not prev or not (prev[0].isupper() or prev[0].isdigit()):
                    break
                if prev.endswith(":") or len(prev) > 18:
                    break
                start -= 1
            run = line[start:i + 2]
            for v in line[i + 2:i + 4]:      # "United States", "USA"
                if COUNTRY.match(v.text.strip()):
                    run = run + [v]
                else:
                    break
            if len(run) >= 2:
                out.append(run)
    # Second pass: catch glued tokens like "Dallas.TX" or "Orlando:FL" that
    # OCR produced as a single word. The whole token is the locality.
    seen_ids = {w.idx for run in out for w in run}
    for line in lines:
        for w in line:
            if w.idx in seen_ids:
                continue
            m = _GLUED_CITY_STATE.match(w.text.strip())
            if m and STATE.match(m.group("state")):
                out.append([w])
    return out
