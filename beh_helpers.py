"""
BehavioralHelpers.py

Small building blocks for analysing vcfrop_events.csv
(the table made by build_vcfrop_events.py).

Each add_... function takes the events table and returns a copy
with new columns. Nothing here plots or averages.

    import BehavioralHelpers as bh

    events = bh.load_events()
    events = bh.add_recalled(events)
    events = bh.add_intrusion(events)
"""

import pandas as pd


# =====================================================================
# LOADING AND FILTERING
# =====================================================================

def load_events(path="vcfrop_events.csv"):
    """
    In:  path to the events CSV.
    Out: the events table.
    """
    return pd.read_csv(path)


def get_words(events):
    """Out: only the rows for words that were shown (real lists, no practice)."""
    return events[events.trial_type == "WORD"]


def get_recalls(events):
    """Out: only the rows for words that were said."""
    return events[events.trial_type == "REC_WORD"]


def save_events(events, path="vcfrop_events_scored.csv"):
    """
    Write the events table to a CSV file. An existing file is replaced.

    In:  the events table, and where to write it.
    Out: nothing. Prints what was written.
    """
    events.to_csv(path, index=False)
    print(f"Wrote {len(events)} rows and {len(events.columns)} columns to {path}")


# =====================================================================
# RECALLED
# =====================================================================

def add_recalled(events):
    """
    Was each shown word said later, in the recall of the same list?
    Only the word counts. The spoken number is ignored.

    In:  the events table.
    Out: a copy with one new column, filled on WORD rows only:

         recalled   True   the word was said at least once in that list
                    False  it was not
                    empty  the list has no annotation, so we cannot know
    """
    events = events.copy()

    # Every (list, word) that was said at least once.
    said = get_recalls(events)
    said_in_list = set(zip(said.subject, said.session, said.trial, said.item_name))

    # Look each row's word up in that set.
    this_row = zip(events.subject, events.session, events.trial, events.item_name)
    recalled = pd.Series([row in said_in_list for row in this_row],
                         index=events.index, dtype="boolean")

    # Keep the answer only where it means something.
    not_a_shown_word = events.trial_type != "WORD"
    not_annotated = events.ann_status == "none"
    events["recalled"] = recalled.mask(not_a_shown_word | not_annotated)

    return events


# =====================================================================
# INTRUSIONS
# =====================================================================

def add_intrusion(events):
    """
    Was each said word from the list being recalled? If not, where is it from?

    In:  the events table.
    Out: a copy with two new columns, filled on REC_WORD rows only:

         intrusion        False  the word is one of that list's 15 words
                          True   it is not

         intrusion_type   "PLI"  prior-list intrusion: the word was shown
                                 earlier in the same session, in another list
                          "ELI"  extra-list intrusion: anything else
                          empty  not an intrusion

    Notes
    - A word repeated within a recall is still "not an intrusion".
    - Words shown in an earlier SESSION count as ELI, as in the course.
    - ELI includes filler the annotator typed as a word ("UM").
      Those have item_num = -1.
    """
    events = events.copy()

    # Words of each real list:  (list, word).
    words = get_words(events)
    in_this_list = set(zip(words.subject, words.session, words.trial, words.item_name))

    # When each word was shown in a session, practice lists included:
    # (subject, session, word) -> time.
    shown = events[events.trial_type.isin(["WORD", "PRACTICE_WORD"])]
    time_shown = shown.groupby(["subject", "session", "item_name"]).mstime.min().to_dict()

    def label(row):
        """One said word -> '' (from this list), 'PLI' or 'ELI'."""
        if (row.subject, row.session, row.trial, row.item_name) in in_this_list:
            return ""
        shown_at = time_shown.get((row.subject, row.session, row.item_name))
        if shown_at is not None and shown_at < row.mstime:
            return "PLI"
        return "ELI"

    # Label every said word.
    said = get_recalls(events)
    labels = pd.Series([label(row) for row in said.itertuples()], index=said.index)

    # Write the two columns. Rows that are not said words stay empty.
    events["intrusion"] = pd.Series(pd.NA, index=events.index, dtype="boolean")
    events["intrusion_type"] = pd.Series(pd.NA, index=events.index, dtype="object")

    events.loc[said.index, "intrusion"] = (labels != "").to_numpy()
    events.loc[labels[labels != ""].index, "intrusion_type"] = labels[labels != ""]

    return events


# =====================================================================
# QUICK LOOK  (runs only with:  python BehavioralHelpers.py)
# =====================================================================

if __name__ == "__main__":
    events = add_intrusion(add_recalled(load_events()))

    # Human-annotated lists of sessions 1-5.
    use = events[(events.ann_status == "human") & (events.session >= 1)]

    print("Share of shown words that were recalled:",
          round(get_words(use).recalled.mean(), 3))
    print("\nSaid words:")
    print(get_recalls(use).intrusion_type.fillna("from this list").value_counts().to_string())
