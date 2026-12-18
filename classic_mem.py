
from collections import Counter
import numpy as np
import pandas as pd

# Called from main.py, the events must already have the `recalled` and `intrusion` columns.

LIST_LENGTH = 15
LIST = ["subject", "session", "trial"]
LIST_TYPES = ["random", "temporal"]


# =========== PREP ===========



def choose_lists(events, sessions=(1, 2, 3, 4, 5), ann_status=("human","auto")):
    """

    Keeps ann_status rows, and drops session zero
    
    """
    for column in ["recalled", "intrusion"]:
        if column not in events.columns:
            raise ValueError(f"The events have no '{column}' column. "
                             f"Run add_recalled and add_intrusion first.")

    keep = events.session.isin(sessions) & events.ann_status.isin(ann_status)
    return events[keep]


def get_shown_words(events):
    """
    
    Makes one word per row, T/F if recalled
    
    """
    words = events[events.trial_type == "WORD"].copy()
    words["recalled"] = words["recalled"].astype(float)
    return words


def get_said_sequences(events):
    """

    Gives one line per list {(subject, session, list number): [recall order]}
    e.g ('LTP657', 1, 0.0): [12, 15, 1, 2, 7, 4, 14]
    
    """
    words = events[events.trial_type == "WORD"]
    said = events[events.trial_type == "REC_WORD"].sort_values(LIST + ["rectime"])

    position_of = dict(zip(zip(words.subject, words.session, words.trial, words.item_name),
                           words.serialpos))

    sequences = {this_list: [] for this_list in zip(words.subject, words.session, words.trial)}

    for row in said.itertuples():
        this_list = (row.subject, row.session, row.trial)
        position = int(position_of.get((*this_list, row.item_name), 0))

        is_intrusion = row.intrusion == True
        is_repeat = position in sequences[this_list]
        if is_intrusion or is_repeat:
            position = 0

        sequences[this_list].append(position)

    return sequences


def get_list_types(events):
    """

    Gives the type of each list {(subject, session, list number): "random" or "temporal"}
    Same keys as get_said_sequences, so the two go together

    """
    words = events[events.trial_type == "WORD"]
    return dict(zip(zip(words.subject, words.session, words.trial), words.list_type))


def people_with_enough_lists(words, min_lists=20):
    """

    Marks ppl that have at least 2 sessions completed not including zero
    
    """
    lists_per_person = words.drop_duplicates(LIST).groupby("subject").size()
    return list(lists_per_person[lists_per_person >= min_lists].index)



# ========= CALCULATING GRAPHS & ERRORS ==================



def recall_probability(words, people, by_type=False):
    """

    Returns avg number per person as word recalled / all words available; avg across people
    by_type=True: the same for random and temporal lists apart
    
    """
    per_person = words.groupby("subject").recalled.mean()

    # One row per person, one column per list type. The average is then one value per list type.
    if by_type:
        per_person = words.groupby(["subject", "list_type"]).recalled.mean().unstack("list_type")

    too_few = [person for person in per_person.index if person not in people]
    average = per_person.loc[people].mean()
    return per_person, too_few, average


def serial_position_curve(words, people, by_type=False):
    """

    Gives one row per person, it is their SPC (across all lists how many times position was recalled / how many times it was available)
    Gives mean for each position across people and SEM
    by_type=True: mean and SEM get one column per list type

    """
    # The same calculation twice: on the random lists only, then on the temporal lists only.
    if by_type:
        mean, error = {}, {}
        for which in LIST_TYPES:
            mean[which], error[which] = serial_position_curve(words[words.list_type == which], people)
        return pd.DataFrame(mean), pd.DataFrame(error)

    per_person = words.groupby(["subject", "serialpos"]).recalled.mean().unstack()
    per_person = per_person.loc[people]

    mean = per_person.mean()
    error = per_person.std(ddof=1) / np.sqrt(per_person.notna().sum())
    return mean, error


def _for_each_type(calculate, sequences, people, list_types):
    """

    Runs first_recall or lag_crp twice: on the random lists only, then on the temporal lists only
    Gives mean and SEM with one column per list type

    """
    mean, error = {}, {}
    for which in LIST_TYPES:
        these = {this_list: sequence for this_list, sequence in sequences.items()
                 if list_types[this_list] == which}
        mean[which], error[which] = calculate(these, people)
    return pd.DataFrame(mean), pd.DataFrame(error)


def first_recall(sequences, people, list_types=None):
    """
    For each person, number of times a word with X position was said first / number of lists (one list = one chance)
    One row per list -> one row per person -> one value per position
    Final is for each position avg across all ppl first recall probability with error
    Pass list_types (from get_list_types): mean and SEM get one column per list type
    """
    if list_types is not None:
        return _for_each_type(first_recall, sequences, people, list_types)

    first_said = pd.DataFrame(
        [{"subject": subject, "first": sequence[0] if sequence else 0}
         for (subject, session, trial), sequence in sequences.items()])

    per_person = first_said.groupby("subject")["first"].value_counts(normalize=True).unstack(fill_value=0)
    per_person = per_person.reindex(columns=range(1, LIST_LENGTH + 1), fill_value=0)
    per_person = per_person.loc[people]

    mean = per_person.mean()
    error = per_person.std(ddof=1) / np.sqrt(per_person.notna().sum())
    return mean, error


def lag_crp(sequences, people, list_types=None):
    """
    For jumps across two consecutive reecalls, times it happened / times it was available 
    Before each jump, ask "what words are still unsaid and how far is each one" adds +1 to every possible lag
    Skip pairs with intrusions or repeats
    Pass list_types (from get_list_types): mean and SEM get one column per list type
    """
    if list_types is not None:
        return _for_each_type(lag_crp, sequences, people, list_types)

    made = Counter()       
    possible = Counter()    

    for (subject, session, trial), sequence in sequences.items():
        already_said = set()

        for now, following in zip(sequence, sequence[1:]):
            if now > 0:
                already_said.add(now)
            if now == 0 or following == 0:
                continue

            for position in range(1, LIST_LENGTH + 1):
                if position not in already_said:
                    possible[(subject, position - now)] += 1
            made[(subject, following - now)] += 1

    lags = range(-(LIST_LENGTH - 1), LIST_LENGTH)
    per_person = pd.DataFrame(index=people, columns=lags, dtype=float)
    for subject in people:
        for lag in lags:
            if lag != 0 and possible[(subject, lag)] > 0:
                per_person.loc[subject, lag] = made[(subject, lag)] / possible[(subject, lag)]

    mean = per_person.mean()
    error = per_person.std(ddof=1) / np.sqrt(per_person.notna().sum())
    return mean, error


def print_recall_errors(events, people):
    """

    Prints each person's count devided by their number of lists:  
    Correct, repeats (words from the same list)
    PLIs (word from the same session, not current list) from the list
    ELIs (everythign else split into word pool / non word pool)
    
    """
    events = events[events.subject.isin(people)]
    said = events[events.trial_type == "REC_WORD"].sort_values(LIST + ["rectime"]).copy()

    from_list = (said.intrusion == False).astype(bool)
    said_before = said.duplicated(LIST + ["item_name"])

    said["kind"] = "ELI"
    said.loc[said.intrusion_type == "PLI", "kind"] = "PLI"
    said.loc[from_list, "kind"] = "correct"
    said.loc[from_list & said_before, "kind"] = "repeat"

    is_eli = said.kind == "ELI"
    said.loc[is_eli & (said.item_num > 0), "eli_sort"] = "ELI, pool word"
    said.loc[is_eli & (said.item_num < 0), "eli_sort"] = "ELI, not a pool word"

    words = events[events.trial_type == "WORD"]
    lists_per_person = words.drop_duplicates(LIST).groupby("subject").size()

    print(f"\nWhat people said, per list  ({len(people)} people, {lists_per_person.sum()} lists)")
    print(f"{'':24s}{'per list':>10s}{'lowest':>10s}{'highest':>10s}{'total':>8s}")

    rows = [("correct", "kind", "correct"),
            ("repeat", "kind", "repeat"),
            ("PLI", "kind", "PLI"),
            ("ELI", "kind", "ELI"),
            ("  pool word", "eli_sort", "ELI, pool word"),
            ("  not a pool word", "eli_sort", "ELI, not a pool word")]

    for label, column, value in rows:
        these = said[said[column] == value]
        count = these.groupby("subject").size().reindex(people, fill_value=0)
        per_list = count / lists_per_person[people]
        print(f"{label:24s}{per_list.mean():10.2f}{per_list.min():10.2f}"
              f"{per_list.max():10.2f}{count.sum():8d}")