"""
decision_mem.py

Is the typed average connected to what the person remembers?
This file calculates. It draws nothing: all drawing is done by draw.py.

It is meant to be called from main.py, after the prep of numbers_mem:

    import decision_mem as dec
    import draw

    recall, off_by, too_few, link = dec.recall_vs_typed_error(words, spoken, typed, people)
    draw.recall_vs_typed_error(recall, off_by, too_few, link)

    result, pull = dec.regression(words, typed)
    dec.print_regression(result)
    draw.regression(result, pull)

What is in here:

    recall_vs_typed_error   the graph. One dot per person: how much they
                            recall, against how far off their typed average is
    regression              Lynn's regression. Is the typed average pulled
                            toward the tips of the recalled words?
    print_regression        prints the result of the regression

Every answer comes three times: for all lists together, for the random
lists, and for the temporal lists.

The regression needs one extra package:   pip install statsmodels
"""

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


# The columns that together identify one list.
LIST = ["subject", "session", "trial"]

# The three ways every answer is made.
# "random" and "temporal" are the two values of the `list_type` column.
WHICH_LISTS = ["all lists", "random", "temporal"]


# =====================================================================
# THE GRAPH  (returns the numbers to draw)
# =====================================================================

def recall_vs_typed_error(words, spoken, typed, people, within=None):
    """
     do people who recall more words type a more accurate average?

     either correct recall is "ju
    """
    # Mark every shown word: does it count as recalled?
    shown = words.merge(spoken[LIST + ["item_name", "error"]],
                        on=LIST + ["item_name"], how="left")
    if within is None:
        shown["is_recalled"] = shown.recalled == 1
    else:
        # A word with no number has an empty error, so it does not count.
        shown["is_recalled"] = shown.error.abs() <= within

    typed = typed.assign(off_by=typed.error.abs())

    recall, off_by = {}, {}
    for which in WHICH_LISTS:
        these_words = shown if which == "all lists" else shown[shown.list_type == which]
        these_lists = typed if which == "all lists" else typed[typed.list_type == which]

        # One number per person.
        recall[which] = these_words.groupby("subject")["is_recalled"].mean()
        off_by[which] = these_lists.groupby("subject")["off_by"].mean()

    recall, off_by = pd.DataFrame(recall), pd.DataFrame(off_by)
    too_few = [person for person in recall.index if person not in people]

    # How tightly the two go together, across the people with enough lists.
    link = {}
    for which in WHICH_LISTS:
        both = pd.DataFrame({"recall": recall[which], "off_by": off_by[which]})
        both = both.reindex(people).dropna()

        rho, p = spearmanr(both.recall, both.off_by)
        link[which] = {"rho": rho, "p": p, "n": len(both)}

    return recall, off_by, too_few, pd.DataFrame(link).T


def regression(words, typed):
    """
    Just to reiterate, what we're looking for here.  are two possible mechanisms for estimating average value. Participants might maintain a running average during encoding, or they might retrieve individual items from memory when making their estimate.
    
    Here we ask "can we say participants systematically overestimate true average in the direction of values of the words remembered"
    Each observation represents one participant's estimate for one list.


    So we fitted a linear mixed-effects regression. 

    We included actual list average, average of recalled tip values (no matter if they said it right), and their interaction as fixed effects. We included participant-specific random intercepts to account for repeated observations. 

    Both predictors have significant effect. Actual list average has the larger coefficient but recalled-item values predicted estimates. So here we can see that $10 increase in recalled-item average drags $1.7 increase in typed estimated.

    95% confidence intervals (if we repeated the experiment, our coefficients would fall into this area 95% of times)
    
    Since each participant contributed multiple lists, we included random intercepts for participants to account for individual differences in their tendency to overestimate or underestimate tip values.

    """
    # One number per list: the real average, and the average of the recalled tips.
    true = words.groupby(LIST)["value"].mean().rename("true_avg")
    recalled = words[words.recalled == 1].groupby(LIST)["value"].mean().rename("recalled_avg")

    lists = typed[LIST + ["list_type", "typed"]]
    lists = lists.join(true, on=LIST).join(recalled, on=LIST)
    lists = lists.dropna(subset=["typed", "true_avg", "recalled_avg"])

    rows, pull = {}, None
    for which in WHICH_LISTS:
        these = lists if which == "all lists" else lists[lists.list_type == which]
        these = these.copy()

        # Subtract the average from each ingredient.
        these["true_avg"] = these.true_avg - these.true_avg.mean()
        these["recalled_avg"] = these.recalled_avg - these.recalled_avg.mean()

        # groups = who gets their own start. reml=False = maximum likelihood.
        model = smf.mixedlm("typed ~ true_avg * recalled_avg", these, groups=these["subject"])
        fit = model.fit(reml=False)

        # conf_int() gives the two ends of each 95% interval; keep half the width.
        ends = fit.conf_int()
        half_width = (ends[1] - ends[0]) / 2

        rows[which] = {"lists": len(these),
                       "people": these.subject.nunique(),
                       "b_true": fit.params["true_avg"],
                       "p_true": fit.pvalues["true_avg"],
                       "b_recalled": fit.params["recalled_avg"],
                       "p_recalled": fit.pvalues["recalled_avg"],
                       "b_both": fit.params["true_avg:recalled_avg"],
                       "p_both": fit.pvalues["true_avg:recalled_avg"],
                       "range_true": half_width["true_avg"],
                       "range_recalled": half_width["recalled_avg"]}

        # b_true * true + b_recalled * recalled is the same as
        # (b_true + b_recalled) * true + b_recalled * (recalled - true),
        # so the pull is the slope on (recalled - true).
        # fit.resid = what the formula, own starts included, leaves unexplained.
        if which == "all lists":
            distance = lists.recalled_avg - lists.true_avg
            pull = pd.DataFrame({"recalled_minus_true": distance,
                                 "typed_adjusted": fit.params["recalled_avg"] * distance + fit.resid})

    return pd.DataFrame(rows).T, pull


def print_regression(result):
    """
    Print the table from regression() in a readable way.

    In:  result   the first table returned by regression()
    Out: nothing. Prints one line per kind of list.
    """
    print("\nIs the typed average pulled toward the recalled words?")
    print("typed = start + b_true x true + b_recalled x recalled"
          " + b_both x true x recalled + own start per person\n")
    print(f"{'':12s}{'lists':>6s}{'people':>8s}"
          f"{'b_true':>9s}{'p':>7s}{'b_recalled':>12s}{'p':>7s}{'b_both':>9s}{'p':>7s}")

    for which, row in result.iterrows():
        print(f"{which:12s}{int(row.lists):6d}{int(row.people):8d}"
              f"{row.b_true:9.3f}{_p_text(row.p_true):>7s}"
              f"{row.b_recalled:12.3f}{_p_text(row.p_recalled):>7s}"
              f"{row.b_both:9.3f}{_p_text(row.p_both):>7s}")

    print("\nb_recalled is the pull. Above 0 with a small p = the typed average"
          " leans toward the recalled words.")


def _p_text(p):
    """Write a p-value the usual way: .034, or <.001 when it is tiny."""
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}".lstrip("0")
