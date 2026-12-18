
# Functions should be called from main.py, the events must already have the `intrusion` column.

LIST = ["subject", "session", "trial"]

LOWEST_TIP = 1
HIGHEST_TIP = 50

BIGGEST_ERROR_SHOWN = 20


# ========== PREP ============


def get_spoken_numbers(events):
    """

    Matches each WORD recalled correctly with number tip
    Output table with one row per word: subject - session - trial - WORD - seriapos - true tip - said tip - error

    """
    words = events[events.trial_type == "WORD"]

    said = events[events.trial_type.isin(["REC_WORD", "REC_WORD_VV", "ITEM_VALUE_RECALL"])]
    said = said.sort_values(LIST + ["rectime"]).copy()

    said["next_type"] = said.groupby(LIST).trial_type.shift(-1)
    said["spoken"] = said.groupby(LIST).value.shift(-1)

    recalled = said[said.trial_type == "REC_WORD"]
    recalled = recalled[recalled.intrusion == False]
    recalled = recalled.drop_duplicates(LIST + ["item_name"]).copy()
    recalled["recall_order"] = recalled.groupby(LIST).cumcount() + 1

    next_is_number = recalled.next_type == "ITEM_VALUE_RECALL"
    is_possible_tip = recalled.spoken.between(LOWEST_TIP, HIGHEST_TIP)
    recalled = recalled[next_is_number & is_possible_tip]

    shown = words[LIST + ["list_type", "item_name", "serialpos", "value"]].rename(columns={"value": "tip"})
    pairs = recalled[LIST + ["item_name", "recall_order", "spoken"]].merge(shown, on=LIST + ["item_name"])
    for column in ["serialpos", "tip", "spoken"]:
        pairs[column] = pairs[column].astype(int)
    pairs["error"] = pairs.spoken - pairs.tip

    return pairs[LIST + ["list_type", "item_name", "serialpos", "recall_order", "tip", "spoken", "error"]]

def get_typed_averages(events):
    """

    Gives table with one row per list: session - trial - list_type - typed avg - true avg (rounded) - error points

    """
    typed = events[events.trial_type == "AVG_VALUE_RECALL"]
    typed = typed[LIST + ["list_type", "value", "list_mean"]]
    typed = typed.rename(columns={"value": "typed", "list_mean": "true_average"})
    typed = typed.dropna(subset=["typed"]).copy()

    # Typed averages are whole numbers, so the true average is rounded to match.
    typed["true_average"] = typed.true_average.round()
    typed["error"] = typed.typed - typed.true_average
    return typed


def describe(table, what=None, by_type=False):
    """

    Helper to annotate the error graph 

    """
    n_lists = len(table.drop_duplicates(LIST))
    n_people = table.subject.nunique()

    text = f"{n_lists:,} lists, {n_people} people"
    if by_type:
        lists_per_type = table.drop_duplicates(LIST).groupby("list_type").size()
        split = ", ".join(f"{n:,} {list_type}" for list_type, n in lists_per_type.items())
        text = f"{n_lists:,} lists ({split}), {n_people} people"
    if what is not None:
        text = f"{len(table):,} {what}, " + text
    return text


# ====== CALCULATE GRAPHS =========


def error_histogram(spoken, by_type=False):
    """

    Pool all said numbers, tally all errors. 
    Devide each tally by all correctly recalled words followed by valid number

    """
    errors_shown = range(-BIGGEST_ERROR_SHOWN, BIGGEST_ERROR_SHOWN + 1)

    how_many = spoken.error.value_counts()
    share = how_many.reindex(errors_shown, fill_value=0) / len(spoken)

    outside = (spoken.error.abs() > BIGGEST_ERROR_SHOWN).mean()

    # One column per list type, each divided by its own number of spoken numbers.
    if by_type:
        how_many = spoken.groupby("list_type").error.value_counts().unstack("list_type", fill_value=0)
        n_spoken = spoken.groupby("list_type").size()
        share = how_many.reindex(errors_shown, fill_value=0) / n_spoken

        is_outside = spoken.error.abs() > BIGGEST_ERROR_SHOWN
        outside = is_outside.groupby(spoken.list_type).mean()

    return share, outside


def share_exact(spoken, people, by_type=False):
    """

    For each person, checks if get_spoken_numbers gave an error, tallies exact recalls
    Gives avg across people, exactly right numbers / recalled words followed by a valid number

    """
    exactly_right = spoken.error == 0
    per_person = exactly_right.groupby(spoken.subject).mean()

    # One row per person, one column per list type. The average is then one value per list type.
    if by_type:
        per_person = exactly_right.groupby([spoken.subject, spoken.list_type]).mean().unstack("list_type")

    too_few = [person for person in per_person.index if person not in people]
    average = per_person.reindex(people).mean()
    return per_person, too_few, average


def typed_vs_true(typed):
    """

    For each trial, gives data for x axis (true average) and y axis (typed average)
    
    """
    # Labelled by list type, so true_average["random"] gives the random lists only.
    by_type = typed.set_index("list_type")
    return by_type.true_average, by_type.typed


def typed_error(typed, people, constant_guess=25, by_type=False):
    """
    
    For each person, take list average error (without sign) / number of lists

    Give value for avg across all people + value for what if they just typed 25

    """

    off_by = typed.error.abs()
    per_person = off_by.groupby(typed.subject).mean()

    # One row per person, one column per list type. The average is then one value per list type.
    if by_type:
        per_person = off_by.groupby([typed.subject, typed.list_type]).mean().unstack("list_type")

    # The guess is the same 25 whatever the list type, so it stays one value over all lists.
    guess_off_by = (constant_guess - typed.true_average).abs()
    guess_per_person = guess_off_by.groupby(typed.subject).mean()

    too_few = [person for person in per_person.index if person not in people]
    average = per_person.reindex(people).mean()
    benchmark = guess_per_person.reindex(people).mean()
    return per_person, too_few, average, benchmark


def type_difference(per_person, people):
    """

    Text to go under the by_type graphs 2 and 4: how far apart the two list types are
    Takes the per_person table from share_exact or typed_error, called with by_type=True

    """
    # One number per person: above 0 means their temporal lists were higher.
    difference = (per_person.temporal - per_person.random).reindex(people)

    # TODO(human): sum `difference` up in one sentence and return it.
    return None


def print_counts(events, spoken, typed):

    
    words = events[events.trial_type == "WORD"]
    n_lists = len(words.drop_duplicates(LIST))
    n_recalled = int((words.recalled == True).sum())
    n_lists_with_number = len(spoken.drop_duplicates(LIST))

    print("\nWhat goes into the number graphs")
    print(f"  lists chosen               {n_lists:6,}   ({words.subject.nunique()} people)")
    print(f"  recalled words             {n_recalled:6,}")
    print(f"    with a spoken number     {len(spoken):6,}   (from {n_lists_with_number:,} lists)")
    print(f"    with no number           {n_recalled - len(spoken):6,}")
    print(f"  typed averages             {len(typed):6,}   ({typed.subject.nunique()} people)")
