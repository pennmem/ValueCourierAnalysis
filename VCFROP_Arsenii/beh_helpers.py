
import pandas as pd

# Building blocks for vcfrop_events.csv (made by build_events.py)
# Each add_... returns a copy of the events with new columns, nothing is plotted or averaged here


# =========== LOADING AND FILTERING ===========



def load_events(path="vcfrop_events.csv"):
    """

    Reads the events CSV

    """
    return pd.read_csv(path)


def get_words(events):
    """

    Keeps only shown words (real lists, no practice)

    """
    return events[events.trial_type == "WORD"]


def get_recalls(events):
    """

    Keeps only said words

    """
    return events[events.trial_type == "REC_WORD"]


def save_events(events, path="vcfrop_events_scored.csv"):
    """

    Writes the events to CSV, an existing file is replaced

    """
    events.to_csv(path, index=False)
    print(f"Wrote {len(events)} rows and {len(events.columns)} columns to {path}")



# =========== RECALLED ===========



def add_recalled(events):
    """

    Adds `recalled` on WORD rows: T/F if the word was said at least once in the recall of the same list
    Empty if the list has no annotation. Spoken numbers are ignored

    """
    events = events.copy()

    said = get_recalls(events)
    said_in_list = set(zip(said.subject, said.session, said.trial, said.item_name))

    this_row = zip(events.subject, events.session, events.trial, events.item_name)
    recalled = pd.Series([row in said_in_list for row in this_row],
                         index=events.index, dtype="boolean")

    not_a_shown_word = events.trial_type != "WORD"
    not_annotated = events.ann_status == "none"
    events["recalled"] = recalled.mask(not_a_shown_word | not_annotated)

    return events



# =========== INTRUSIONS ===========



def add_intrusion(events):
    """

    Adds two columns on REC_WORD rows
    intrusion: T/F, the word is not one of that list's 15 words
    intrusion_type: "PLI" (shown earlier in the same session, in another list), "ELI" (anything else), empty if not an intrusion
    A repeat is not an intrusion. Words from an earlier session count as ELI
    ELI includes filler typed as a word ("UM"), those have item_num = -1

    """
    events = events.copy()

    words = get_words(events)
    in_this_list = set(zip(words.subject, words.session, words.trial, words.item_name))

    # (subject, session, word) -> first time shown, practice lists included
    shown = events[events.trial_type.isin(["WORD", "PRACTICE_WORD"])]
    time_shown = shown.groupby(["subject", "session", "item_name"]).mstime.min().to_dict()

    def label(row):
        """One said word -> '' (from this list), 'PLI' or 'ELI'"""
        if (row.subject, row.session, row.trial, row.item_name) in in_this_list:
            return ""
        shown_at = time_shown.get((row.subject, row.session, row.item_name))
        if shown_at is not None and shown_at < row.mstime:
            return "PLI"
        return "ELI"

    said = get_recalls(events)
    labels = pd.Series([label(row) for row in said.itertuples()], index=said.index)

    events["intrusion"] = pd.Series(pd.NA, index=events.index, dtype="boolean")
    events["intrusion_type"] = pd.Series(pd.NA, index=events.index, dtype="object")

    events.loc[said.index, "intrusion"] = (labels != "").to_numpy()
    events.loc[labels[labels != ""].index, "intrusion_type"] = labels[labels != ""]

    return events



# =========== QUICK LOOK (python beh_helpers.py) ===========



if __name__ == "__main__":
    events = add_intrusion(add_recalled(load_events()))

    # Human-annotated lists, sessions 1-5
    use = events[(events.ann_status == "human") & (events.session >= 1)]

    print("Share of shown words that were recalled:",
          round(get_words(use).recalled.mean(), 3))
    print("\nSaid words:")
    print(get_recalls(use).intrusion_type.fillna("from this list").value_counts().to_string())
