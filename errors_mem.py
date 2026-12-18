import numpy as np
import pandas as pd

# meant to be called from main.py after get_spoken_numbers from numbers_mem.py has ran

LIST_LENGTH = 15
LIST = ["subject", "session", "trial"]
WHICH_LISTS = ["all lists", "random", "temporal"]

OUTCOMES = ["number exactly right",
            "number off by 1 to 3",
            "number off by 4 to 10",
            "number off by more than 10",
            "recalled, no number",
            "not recalled"]


# ============== CALCULATING GRAPHS ===================

def right_by_position(spoken, people, within=0):
    """

    Per person, take every number recalled for a word at position 7 / how many times the person recalled position 7
    Given the the word is correcty recalled, what was the probability the number said was exactly right based on serial position

    """
    positions = range(1, LIST_LENGTH + 1)

    spoken = spoken[spoken.subject.isin(people)].copy()
    spoken["right"] = spoken.error.abs() <= within

    mean, error = {}, {}
    for which in WHICH_LISTS:
        these = spoken if which == "all lists" else spoken[spoken.list_type == which]

        # One row per person, one column per list position.
        per_person = these.groupby(["subject", "serialpos"])["right"].mean().unstack()
        per_person = per_person.reindex(index=people, columns=positions)

        mean[which] = per_person.mean()
        error[which] = per_person.std(ddof=1) / np.sqrt(per_person.notna().sum())

    return pd.DataFrame(mean), pd.DataFrame(error)


def outcomes_by_position(words, spoken, people):
    """

    For each person take all lists, take each serial position and tally up, the proportions make the plot:

    - Not recalled words 
    - Recalled words, number exactly right 
    - Recalled words, number off 1-3 
    - Recalled words, number off 4-10
    - Recalled words, number off 10+
    - Recalled words, no number

    Then average proprotions each serial position across all people
    
    """

    shown = words[words.subject.isin(people)]
    shown = shown.merge(spoken[LIST + ["item_name", "error"]],
                        on=LIST + ["item_name"], how="left")
    shown["serialpos"] = shown.serialpos.astype(int)

    off_by = shown.error.abs()

    shown["outcome"] = "not recalled"
    shown.loc[shown.recalled == 1, "outcome"] = "recalled, no number"
    shown.loc[off_by == 0, "outcome"] = "number exactly right"
    shown.loc[off_by.between(1, 3), "outcome"] = "number off by 1 to 3"
    shown.loc[off_by.between(4, 10), "outcome"] = "number off by 4 to 10"
    shown.loc[off_by > 10, "outcome"] = "number off by more than 10"

    shares = {}
    for which in WHICH_LISTS:
        these = shown if which == "all lists" else shown[shown.list_type == which]

        per_person = these.groupby(["subject", "serialpos"]).outcome.value_counts(normalize=True)
        per_person = per_person.unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)

        shares[which] = per_person.groupby("serialpos").mean()

    return shares


def right_by_order(spoken, people, within=0):
    """

    Look at correctly recalled words, per person at each recall position tally up share of words with exactly right number, share of words within 10

    Average each recalled position across people

    Later positions are averaged over fewer people: only those who recalled that many words.
    n_people = how many people are in the average at each recall position (all lists)

    IMPORTANT: I thought this hike could be artificial, as only few people reach to the end, and they evidently have better memory. 
    So in previous version, I leftout people that recalled less than three words, and plot until 8. But then I was like I'm making pretty heavy data selection here
    """
    orders = range(1, LIST_LENGTH + 1)

    spoken = spoken[spoken.subject.isin(people) & spoken.recall_order.isin(orders)].copy()
    spoken["right"] = spoken.error.abs() <= within

    n_people = spoken.groupby("recall_order").subject.nunique().reindex(orders, fill_value=0)

    mean, error = {}, {}
    for which in WHICH_LISTS:
        these = spoken if which == "all lists" else spoken[spoken.list_type == which]

        per_person = these.groupby(["subject", "recall_order"])["right"].mean().unstack()
        per_person = per_person.reindex(index=people, columns=orders)

        mean[which] = per_person.mean()
        error[which] = per_person.std(ddof=1) / np.sqrt(per_person.notna().sum())

    return pd.DataFrame(mean), pd.DataFrame(error), n_people


def for_each_within(calculate, spoken, people, withins=(0, 3, 10)):
    """

    Runs right_by_position or right_by_order once per version of "right" (exact, off by 3 at most, off by 10 at most)
    and keeps the "all lists" column of each

    Gives mean and SEM with one column per version: 0, 3, 10

    """
    mean, error = {}, {}
    for within in withins:
        # right_by_order gives a third thing back (n_people), which is not needed here.
        result = calculate(spoken, people, within)
        mean[within] = result[0]["all lists"]
        error[within] = result[1]["all lists"]

    return pd.DataFrame(mean), pd.DataFrame(error)
