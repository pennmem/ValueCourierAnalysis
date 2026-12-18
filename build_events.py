"""
build_vcfrop_events.py

Turns the raw VCFROP data folder into ONE events table.

Run it from the top VCFROP folder:

    python build_vcfrop_events.py

In:   DATA_DIR/LTPxxx/session_N/    (session.jsonl, *.lst, *.ann)
Out:  vcfrop_events.csv             one row per event (word shown, word said, ...)
      vcfrop_events.json            what every column and row type means
      vcfrop_build_log.txt          problems found + what is annotated

The table holds only what was RECORDED. Nothing is scored here.
"Was this word recalled?" and "which number goes with which word?"
belong in analysis helpers that read this table.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


# =====================================================================
# SETTINGS  (the only part you should need to edit)
# =====================================================================

# Folder that holds the LTPxxx participant folders.
DATA_DIR = "cml/data/eeg/scalp/ltp/VCFROP"

# Where the three output files go ("." = the folder you run from).
OUTPUT_DIR = "."

# Folders that are not real participants.
EXCLUDE_SUBJECTS = ["LTP9999"]

# Folders saved under a mistyped ID:  folder name -> the real participant.
# Their sessions are added to the real participant. To throw a folder's
# data away instead, put it in EXCLUDE_SUBJECTS.
RENAME_SUBJECTS = {"LTP965": "LTP695"}

EXPERIMENT = "VCFROP"
WORDS_PER_LIST = 15
RECALL_MS = 75_000              # length of the recall recording
VALUE_RANGE = (1, 50)           # tips are whole numbers in this range


# =====================================================================
# NAMES
# =====================================================================

# Game-log event  ->  row type in our table.
# Events that are not listed here are ignored.
MARKERS = {
    "versions":                      "SESS_START",          # the game was launched
    "start deliveries":              "TRIAL_START",         # a list begins
    "start practice deliveries":     "TRIAL_START",
    "object presentation begins":    "WORD",                # a word and its tip are shown
    "stop deliveries":               "TRIAL_END",           # last delivery of the list
    "stop practice deliveries":      "TRIAL_END",
    "value recall":                  "AVG_VALUE_RECALL",    # the typed average
    "object recall recording start": "REC_START",
    "object recall recording stop":  "REC_END",
    "start required break":          "BREAK_START",
    "stop required break":           "BREAK_END",
    "stop trials":                   "SESS_END",
    "final compensation":            "FINAL_COMPENSATION",
}

# Row type  ->  what it means.
TRIAL_TYPE_INFO = {
    "WORD":               "A word shown with its tip (game log).",
    "AVG_VALUE_RECALL":   "The average tip the participant typed (game log).",
    "REC_WORD":           "A word the participant said (annotation file).",
    "ITEM_VALUE_RECALL":  "A number the participant said (annotation file).",
    "REC_WORD_VV":        "A sound that is not a word, '<>' (annotation file).",
    "SESS_START":         "The game was launched. More than one = it was restarted.",
    "TRIAL_START":        "A list (delivery day) begins.",
    "TRIAL_END":          "The last delivery of the list is done.",
    "REC_START":          "The recall recording starts.",
    "REC_END":            "The recall recording stops.",
    "BREAK_START":        "The mid-session break starts.",
    "BREAK_END":          "The mid-session break ends.",
    "SESS_END":           "All lists are done.",
    "FINAL_COMPENSATION": "The bonus shown at the end.",
    "PRACTICE_*":         "Same as above, for a practice list (session 0 only).",
}

# Column  ->  what it means.  This is also the column order of the CSV.
COLUMN_INFO = {
    "subject":      "Participant ID.",
    "experiment":   "Always VCFROP.",
    "session":      "Visit number. 0 = first visit (town learning, practice, 5 lists).",
    "trial":        "List number within the session, starting at 0. Empty for session-level rows.",
    "trial_type":   "What happened on this row. See trial_types.",
    "mstime":       "Time on the game computer's clock, in ms. Only differences are meaningful.",
    "rectime":      "Spoken rows only: ms from the start of the recall recording.",
    "item_name":    "The word shown (WORD) or said (REC_WORD). Uppercase, underscores for spaces.",
    "item_num":     "The word's number in the word pool (1-373). -1 = said word is not in the pool.",
    "serialpos":    "WORD only: position of the word in its list (1-15), as logged by the game.",
    "value":        "WORD: tip shown. ITEM_VALUE_RECALL: number said. AVG_VALUE_RECALL: number typed.",
    "list_mean":    "AVG_VALUE_RECALL only: the true mean tip of the list, as logged by the game.",
    "list_type":    "How the tips were ordered in this list: 'random' or 'temporal'.",
    "store_name":   "WORD only: the store the word was delivered to.",
    "store_x":      "WORD only: store position in the town, x.",
    "store_z":      "WORD only: store position in the town, z.",
    "ann_status":   "Annotation of this list: 'human', 'auto' (machine draft nobody has opened) or 'none'.",
    "annotator":    "Who annotated this list, if a person did.",
    "ann_from_draft": "True if the annotation started as a machine draft (a person may have checked it since).",
    "multiplier":   "FINAL_COMPENSATION only: share of the value bonus earned (0-1).",
    "compensation": "FINAL_COMPENSATION only: value bonus in dollars.",
}
COLUMNS = list(COLUMN_INFO)

# What a list gets when it has no annotation file.
NOT_ANNOTATED = {"ann_status": "none", "annotator": "", "ann_from_draft": False}

# Columns that hold whole numbers.
INTEGER_COLUMNS = ["session", "trial", "mstime", "rectime", "item_num", "serialpos", "value"]


# =====================================================================
# PROBLEM REPORT
# =====================================================================

PROBLEMS = []

def report(where, message):
    """Remember a problem for the build log. Nothing is changed in the data."""
    PROBLEMS.append(f"{where}: {message}")


# =====================================================================
# SMALL HELPERS
# =====================================================================

def join_chars(x):
    """The game logs text as a list of single characters. Glue it back together."""
    if isinstance(x, list) and all(isinstance(c, str) and len(c) <= 1 for c in x):
        return "".join(x)
    return x


def clean_word(text):
    """One spelling everywhere:  'x-ray machine' -> 'X-RAY_MACHINE'."""
    return re.sub(r"\s+", "_", str(text).strip().upper())


def to_int(text):
    """' 30 ' -> 30.  Anything that is not a whole number -> None."""
    try:
        return int(str(text).strip())
    except ValueError:
        return None


def parse_position(text):
    """'(2.86, 0.23, 57.81)' -> (2.86, 57.81).  The middle number is height."""
    numbers = re.findall(r"-?\d+\.?\d*", str(text))
    if len(numbers) != 3:
        return None, None
    return float(numbers[0]), float(numbers[2])


# =====================================================================
# READING THE RAW FILES
# =====================================================================

def read_wordpool(subject_dir):
    """
    In:  a participant folder.
    Out: {word: number}. The number is the word's place among the unique
         words of wordpool.txt (the file repeats the pool once per launch).
    """
    path = subject_dir / "wordpool.txt"
    if not path.exists():
        report(subject_dir.name, "no wordpool.txt, so shown words get no item_num")
        return {}
    words = [clean_word(line) for line in path.read_text().split("\n") if line.strip()]
    unique_words = list(dict.fromkeys(words))
    return {word: number for number, word in enumerate(unique_words, start=1)}


def read_game_log(path, where):
    """
    In:  path to session.jsonl.
    Out: [(event name, details, time in ms), ...] for the events in MARKERS,
         in file order. Player-position and key lines are skipped.
    """
    skip = ('{"type":"PlayerTransform"', '{"type":"key press/release"')
    events = []
    unreadable = 0

    with open(path, errors="replace") as file:
        for line in file:
            if line.startswith(skip):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                unreadable += 1
                continue
            if entry.get("type") in MARKERS:
                details = {key: join_chars(value) for key, value in entry.get("data", {}).items()}
                events.append((entry["type"], details, entry.get("time")))

    if unreadable:
        report(where, f"{unreadable} unreadable line(s) in session.jsonl")
    return events


def read_ann(path, where):
    """
    In:  one annotation file.
    Out: header   status      'human' = a person saved this file
                              'auto'  = machine draft nobody has opened
                  annotator   the person's name, or ''
                  from_draft  True if the file started as a machine draft
         spoken   [(ms from recording start, pool number, text), ...]
    """
    annotator, from_draft, spoken = "", False, []

    for line in path.read_text(errors="replace").split("\n"):
        if line.startswith("#"):                      # header line
            if line.startswith("#Annotator:"):
                annotator = line.split(":", 1)[1].strip()
            if line.startswith("#autoann"):
                from_draft = True
            continue
        if not line.strip():
            continue

        parts = line.split("\t")
        try:
            spoken.append((float(parts[0]), int(parts[1]), parts[2].strip()))
        except (ValueError, IndexError):
            report(where, f"cannot read line {line!r} in {path.name}")

    # The annotation program writes the person's name when they save.
    if annotator:
        status = "human"
    elif from_draft:
        status = "auto"
    else:
        status = "unknown"
        report(where, f"{path.name} has no annotator name and no machine-draft mark")

    header = {"ann_status": status, "annotator": annotator, "ann_from_draft": from_draft}
    return header, spoken


# =====================================================================
# TURNING THE RAW FILES INTO ROWS
# =====================================================================

def rows_from_log(events):
    """
    In:  events from read_game_log().
    Out: one row (a dict) per event. Each row also carries three working
         fields: its list number, practice yes/no, and which launch it is from.
    """
    rows = []
    launch, trial, practice = 0, None, False

    for name, details, time in events:
        row = {"trial_type": MARKERS[name], "mstime": time}

        # Keep track of where we are in the session.
        if name == "versions":
            launch += 1
            trial, practice = None, False
        elif name in ("start deliveries", "start practice deliveries"):
            trial = details.get("trial number")
            practice = "practice" in name

        # Details that only some events carry.
        if name == "object presentation begins":
            store_x, store_z = parse_position(details.get("store position"))
            row.update(
                item_name=clean_word(details.get("item name")),
                serialpos=details.get("serial position"),
                value=details.get("store value"),
                list_type=str(details.get("store point type", "")).lower(),
                store_name=details.get("store name"),
                store_x=store_x,
                store_z=store_z,
            )
        elif name == "value recall":
            row.update(
                value=to_int(details.get("typed response")),
                list_mean=details.get("actual value"),
            )
        elif name == "final compensation":
            row.update(
                multiplier=details.get("multiplier"),
                compensation=details.get("compensation"),
            )

        row.update(trial=trial, practice=practice, launch=launch)
        rows.append(row)

        # The list is over once the recall recording stops.
        if name == "object recall recording stop":
            trial, practice = None, False

    return rows


def drop_restarted_lists(rows, where):
    """
    If the game was relaunched and a list was shown again, keep only the last
    showing. That is the one the recordings and annotations belong to.

    In:  rows from rows_from_log().
    Out: the same rows without the earlier showings.
    """
    # For every list: the last launch in which its words were shown.
    last_launch = {}
    for row in rows:
        if row["trial_type"] == "WORD":
            last_launch[(row["practice"], row["trial"])] = row["launch"]

    kept, dropped = [], set()
    for row in rows:
        this_list = (row["practice"], row["trial"])
        if row["launch"] < last_launch.get(this_list, 0):
            dropped.add(this_list)
        else:
            kept.append(row)

    for practice, trial in sorted(dropped):
        kind = "practice list" if practice else "list"
        report(where, f"{kind} {trial} was shown again after a restart; kept the last showing")
    return kept


def classify_spoken(text):
    """
    In:  the text of one annotation line, e.g. 'TUNIC', '19' or '<>'.
    Out: the row type.
    """
    if text == "<>":
        return "REC_WORD_VV"            # a sound that is not a word
    if text.isdigit():
        return "ITEM_VALUE_RECALL"      # a spoken number
    return "REC_WORD"                   # everything else counts as a word


def rows_from_annotations(session_dir, rec_start, where):
    """
    In:  session_dir   folder with the .ann files
         rec_start     {(practice, list number): mstime of REC_START}
    Out: rows          one row per thing said
         annotation    {(practice, list number): header from read_ann()}
    """
    rows, annotation = [], {}

    for path in sorted(session_dir.glob("*.ann")):
        # '3.ann' -> list 3,  'practice-0.ann' -> practice list 0
        match = re.fullmatch(r"(practice-)?(\d+)\.ann", path.name)
        if not match:
            continue
        practice, trial = bool(match.group(1)), int(match.group(2))

        header, spoken = read_ann(path, f"{where} list {trial}")
        annotation[(practice, trial)] = header
        start = rec_start.get((practice, trial))

        for rectime, item_num, text in spoken:
            row = {
                "trial_type": classify_spoken(text),
                "trial": trial,
                "practice": practice,
                "rectime": rectime,
                "mstime": None if start is None else start + rectime,
            }
            if row["trial_type"] == "REC_WORD":
                row.update(item_name=clean_word(text), item_num=item_num)
            elif row["trial_type"] == "ITEM_VALUE_RECALL":
                row["value"] = int(text)
            rows.append(row)

    return rows, annotation


# =====================================================================
# ONE SESSION
# =====================================================================

def build_session(subject, session, session_dir, pool):
    """
    In:  one session folder and the participant's word pool.
    Out: that session's rows, in time order.
    """
    where = f"{subject} session {session}"

    # 1. Game log -> rows.
    events = read_game_log(session_dir / "session.jsonl", where)
    rows = rows_from_log(events)
    rows = drop_restarted_lists(rows, where)

    # 2. Annotation files -> rows.
    rec_start = {(row["practice"], row["trial"]): row["mstime"]
                 for row in rows if row["trial_type"] == "REC_START"}
    spoken_rows, annotation = rows_from_annotations(session_dir, rec_start, where)
    rows += spoken_rows

    # 3. Fill in what is the same for a whole list or a whole session.
    list_type = {(row["practice"], row["trial"]): row["list_type"]
                 for row in rows if row["trial_type"] == "WORD"}

    for practice, trial in annotation:
        if (practice, trial) not in list_type:
            report(where, f"{trial}.ann exists but the game log has no such list")

    for row in rows:
        this_list = (row["practice"], row["trial"])
        row.update(subject=subject, experiment=EXPERIMENT, session=session)

        if row["trial_type"] == "WORD":
            row["item_num"] = pool.get(row["item_name"])
        if row["trial"] is not None:
            row["list_type"] = list_type.get(this_list)
            row.update(annotation.get(this_list, NOT_ANNOTATED))
        if row["practice"]:
            row["trial_type"] = "PRACTICE_" + row["trial_type"]

    # 4. Time order. Rows without a time go last.
    rows.sort(key=lambda row: float("inf") if row["mstime"] is None else row["mstime"])

    check_session(pd.DataFrame(rows, columns=COLUMNS), session_dir, pool, where)
    return rows


def check_session(table, session_dir, pool, where):
    """Look for problems in one session. Reports them; changes nothing."""

    # --- every real list ---
    words = table[table.trial_type == "WORD"]
    for trial, shown in words.groupby("trial"):
        trial = int(trial)
        here = f"{where} list {trial}"

        # 15 words, in positions 1 to 15.
        positions = [int(p) for p in shown.serialpos]
        if positions != list(range(1, WORDS_PER_LIST + 1)):
            report(here, f"expected positions 1-{WORDS_PER_LIST}, found {positions}")

        # Same words as the .lst file (its last 15 lines, if the list was shown twice).
        lst_file = session_dir / f"{trial}.lst"
        if lst_file.exists():
            lst_words = [clean_word(w) for w in lst_file.read_text().split("\n") if w.strip()]
            if lst_words[-len(shown):] != list(shown.item_name):
                report(here, "words in the game log differ from the .lst file")

        # One typed average, and the logged true mean equals the mean of the tips.
        typed = table[(table.trial_type == "AVG_VALUE_RECALL") & (table.trial == trial)]
        if len(typed) != 1:
            report(here, f"{len(typed)} typed averages (expected 1)")
        elif abs(typed.list_mean.iloc[0] - shown.value.mean()) > 0.01:
            report(here, "logged true mean differs from the mean of the tips")

    # --- everything said ---
    spoken = table[table.rectime.notna()]
    for row in spoken.itertuples():
        here = f"{where} list {int(row.trial)}"

        if pd.isna(row.mstime):
            report(here, "annotated, but the game log has no recording start")
        if not 0 <= row.rectime <= RECALL_MS + 1000:
            report(here, f"something said at {row.rectime:.0f} ms, outside the recording")

        if row.trial_type == "ITEM_VALUE_RECALL":
            if not VALUE_RANGE[0] <= row.value <= VALUE_RANGE[1]:
                report(here, f"spoken number {int(row.value)} is outside {VALUE_RANGE[0]}-{VALUE_RANGE[1]}")

        if row.trial_type == "REC_WORD":
            if any(character.isdigit() for character in row.item_name):
                report(here, f"'{row.item_name}' looks like a mistyped number")
            if row.item_num > 0 and pool.get(row.item_name) != row.item_num:
                report(here, f"'{row.item_name}' is numbered {int(row.item_num)}, "
                             f"but the pool says {pool.get(row.item_name)}")


# =====================================================================
# OUTPUT
# =====================================================================

def coverage_table(events):
    """
    Out: text table, one row per participant, one column per session.
         Each cell is  lists run / annotated by a person / machine draft.
    """
    lists = events[events.trial_type == "WORD"].drop_duplicates(["subject", "session", "trial"])
    cells = lists.groupby(["subject", "session"]).ann_status.apply(
        lambda status: f"{len(status)}/{(status == 'human').sum()}/{(status == 'auto').sum()}")
    return cells.unstack(fill_value="").to_string()


def write_outputs(events, skipped):
    """Write the table, its description, and the build log."""
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    events.to_csv(out / "vcfrop_events.csv", index=False)

    description = {"columns": COLUMN_INFO, "trial_types": TRIAL_TYPE_INFO}
    (out / "vcfrop_events.json").write_text(json.dumps(description, indent=2))

    log = [
        f"Built from: {Path(DATA_DIR).resolve()}",
        f"Rows: {len(events)}   participants: {events.subject.nunique()}   "
        f"sessions: {len(events.drop_duplicates(['subject', 'session']))}",
        "",
        "ROWS BY TYPE",
        events.trial_type.value_counts().to_string(),
        "",
        f"SESSIONS SKIPPED ({len(skipped)})",
        *skipped,
        "",
        f"PROBLEMS FOUND ({len(PROBLEMS)})  -- nothing was changed, fix these at the source",
        *PROBLEMS,
        "",
        "COVERAGE:  lists run / annotated by a person / machine draft",
        coverage_table(events),
    ]
    (out / "vcfrop_build_log.txt").write_text("\n".join(log) + "\n")


# =====================================================================
# MAIN
# =====================================================================

def main():
    data_dir = Path(DATA_DIR)
    if not data_dir.is_dir():
        sys.exit(f"Cannot find the data folder: {data_dir.resolve()}\n"
                 f"Run this from the top VCFROP folder, or edit DATA_DIR.")

    all_rows, skipped = [], []
    built = set()                   # (subject, session) already in the table

    for subject_dir in sorted(data_dir.glob("LTP*")):
        folder = subject_dir.name
        if not subject_dir.is_dir() or folder in EXCLUDE_SUBJECTS:
            continue
        subject = RENAME_SUBJECTS.get(folder, folder)
        print(folder if subject == folder else f"{folder} -> {subject}")
        pool = read_wordpool(subject_dir)

        session_dirs = sorted(subject_dir.glob("session_*"), key=lambda d: int(d.name.split("_")[1]))
        for session_dir in session_dirs:
            session = int(session_dir.name.split("_")[1])

            # A renamed folder must not add a session its participant already has.
            if (subject, session) in built:
                skipped.append(f"{subject} session {session}: folder {folder} holds it too; kept the first")
                continue
            built.add((subject, session))

            # One bad session must not stop the whole build.
            try:
                all_rows += build_session(subject, session, session_dir, pool)
            except Exception as error:
                skipped.append(f"{subject} session {session}: {type(error).__name__}: {error}")

    # One table, fixed column order, whole numbers stored as whole numbers.
    events = pd.DataFrame(all_rows, columns=COLUMNS)
    for column in INTEGER_COLUMNS:
        events[column] = pd.to_numeric(events[column]).round().astype("Int64")

    # Renamed folders are read out of turn, so put each participant's sessions together.
    # A stable sort keeps the time order inside every session.
    events = events.sort_values(["subject", "session"], kind="stable", ignore_index=True)

    write_outputs(events, skipped)
    print(f"\nWrote {len(events)} rows to vcfrop_events.csv")
    print(f"{len(PROBLEMS)} problem(s) and {len(skipped)} skipped session(s): see vcfrop_build_log.txt")


if __name__ == "__main__":
    main()
