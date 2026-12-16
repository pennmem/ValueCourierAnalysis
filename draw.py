"""
draw.py

Drawing and styling only. Nothing here calculates anything.

Each function takes the numbers to draw, plus optional extras.
An extra is drawn only if you pass it:

    draw.curve(x, y)                                # just the line
    draw.curve(x, y, error=se)                      # + error bars
    draw.curve(x, y, error=se, line_at=0.5)         # + a dashed line at 0.5
    draw.curve(x, y, title="My graph")              # + a title
    draw.curve(x, y, save_as="my_graph")            # + saved to figures/my_graph.png

The two kinds of graph:

    draw.curve(...)   a line with a dot at every point
    draw.dots(...)    one dot per person, ordered from lowest to highest

At the bottom there is one function per finished graph. Each holds that
graph's title, labels and axis limits, and calls curve() or dots().
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# SETTINGS
# =====================================================================

OUTPUT_DIR = "figures"
FIGURE_FORMATS = ["png", "pdf"]

# Colours.
BLUE = "#257de0"
ORANGE = "#f47230"
DARK = "#191919"
GREY = "#666666"
LIGHT = "#e6e6e6"


# =====================================================================
# STARTING AND SAVING A GRAPH
# =====================================================================

def new_graph(panels=1, width=8, height=5):
    """
    Start an empty figure.

    In:  panels   how many graphs side by side
    Out: one axis, or a list of axes when panels is more than 1.
    """
    fig, axes = plt.subplots(1, panels, figsize=(width * panels, height))
    if panels == 1:
        return axes
    return list(axes)


def save(ax, name):
    """
    Write the figure that `ax` belongs to, in every format of FIGURE_FORMATS.

    In:  name   file name without extension. It may include a folder:
                "classic_mem/1_recall" -> figures/classic_mem/1_recall.png
    """
    path = Path(OUTPUT_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = ax.figure
    fig.tight_layout()
    for extension in FIGURE_FORMATS:
        fig.savefig(f"{path}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


# =====================================================================
# THE SHARED LOOK AND THE OPTIONAL EXTRAS
# =====================================================================

def _base_look(ax):
    """The look every graph gets: light grid, no box."""
    ax.tick_params(colors=GREY)
    ax.yaxis.grid(True, color=LIGHT, linewidth=1)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(LIGHT)


def _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                line_at, line_label, note, show_legend, save_as):
    """Add each extra that was passed. Anything left as None is skipped."""
    if title is not None:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=DARK)

    # The note goes on a second line under the x label.
    if xlabel is not None or note is not None:
        lines = [text for text in [xlabel, note] if text is not None]
        ax.set_xlabel("\n".join(lines), color=GREY)

    if ylabel is not None:
        ax.set_ylabel(ylabel, color=GREY)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if ylim is not None:
        ax.set_ylim(*ylim)

    # A dashed horizontal line, with its label at the left end.
    if line_at is not None:
        ax.axhline(line_at, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        if line_label is not None:
            ax.text(0.01, line_at, line_label, transform=ax.get_yaxis_transform(),
                    color=GREY, fontsize=10, va="bottom")

    if show_legend:
        ax.legend(frameon=False, loc="best")
    if save_as is not None:
        save(ax, save_as)


# =====================================================================
# A CURVE
# =====================================================================

def curve(x, y, error=None, *, ax=None, label=None, color=BLUE,
          title=None, xlabel=None, ylabel=None, xticks=None, ylim=None,
          line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw a line with a dot at every point.

    In:  x, y     the points. A missing value (NaN) in y breaks the line there.

    Optional, each drawn only if passed:
         error        error bar at every point (same length as y)
         ax           draw on this existing graph instead of a new one
         label        name of this line; turns the legend on
         color        colour of this line
         title, xlabel, ylabel
         xticks       where the x-axis numbers go
         ylim         (lowest, highest) of the y axis
         line_at      a dashed horizontal line at this height
         line_label   text on that line
         note         small text under the x label
         save_as      file name to save under (see save())

    Out: the graph (ax), so more can be drawn on it.
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if error is not None:
        ax.errorbar(x, y, yerr=np.asarray(error, dtype=float), color=GREY,
                    linewidth=0, elinewidth=1.2, zorder=2)

    ax.plot(x, y, color=color, linewidth=2, zorder=3, label=label)
    ax.scatter(x, y, s=60, color=color, edgecolor="white", linewidth=2, zorder=4)

    _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                line_at, line_label, note, label is not None, save_as)
    return ax


# =====================================================================
# ONE DOT PER PERSON
# =====================================================================

def dots(values, hollow=None, *, ax=None, color=BLUE,
         filled_label=None, hollow_label=None,
         title=None, xlabel=None, ylabel=None, ylim=None,
         line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw one dot per person, ordered from lowest to highest.

    In:  values   one number per person (a pandas Series named by person)

    Optional, each drawn only if passed:
         hollow         the people to draw as hollow dots
         filled_label   legend text for the filled dots
         hollow_label   legend text for the hollow dots
         ...and the same extras as curve(): ax, color, title, xlabel, ylabel,
         ylim, line_at, line_label, note, save_as

    Out: the graph (ax).
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    ordered = values.sort_values()
    x = np.arange(1, len(ordered) + 1)
    is_hollow = ordered.index.isin(hollow if hollow is not None else [])

    ax.scatter(x[~is_hollow], ordered[~is_hollow], s=70, color=color,
               edgecolor="white", linewidth=2, zorder=3, label=filled_label)
    if is_hollow.any():
        ax.scatter(x[is_hollow], ordered[is_hollow], s=55, facecolor="white",
                   edgecolor=color, linewidth=1.8, zorder=3, label=hollow_label)

    # People have no meaningful position on the x axis, so no numbers there.
    show_legend = filled_label is not None or hollow_label is not None
    _add_extras(ax, title, xlabel, ylabel, [], ylim,
                line_at, line_label, note, show_legend, save_as)
    return ax


# =====================================================================
# THE CLASSIC MEMORY GRAPHS  (one function per graph)
# =====================================================================

def _who(n_people, error):
    """The small line under a curve: who is in it and what the bars mean."""
    if n_people is None:
        return None
    text = f"{n_people} people."
    if error is not None:
        text += " Vertical bars = standard error across people."
    return text


def recall_probability(per_person, too_few=None, average=None,
                       save_as="classic_mem/1_recall_probability"):
    """
    One dot per person.

    In:  per_person   one recall probability per person

    Optional, each drawn only if passed:
         too_few      the people to draw hollow (too few lists)
         average      a dashed line at this height
    """
    has_hollow = too_few is not None and len(too_few) > 0

    dots(per_person, hollow=too_few,
         filled_label="enough lists (in the averaged curves)" if has_hollow else None,
         hollow_label="too few lists" if has_hollow else None,
         title="Recall probability, one dot per person",
         xlabel="people, ordered from lowest to highest",
         ylabel="share of shown words recalled",
         ylim=(0, 1),
         line_at=average,
         line_label=None if average is None else f"average of the filled dots: {average:.2f}",
         save_as=save_as)


def serial_position_curve(mean, error=None, n_people=None,
                          save_as="classic_mem/2_serial_position_curve"):
    """
    Recall by position in the list.

    In:  mean       one value per list position

    Optional, each drawn only if passed:
         error      error bar at every position
         n_people   adds "N people." under the graph
    """
    curve(mean.index, mean, error,
          title="Serial position curve",
          xlabel="position of the word in the list",
          ylabel="share of lists in which it was recalled",
          xticks=mean.index, ylim=(0, 1),
          note=_who(n_people, error),
          save_as=save_as)


def first_recall(mean, error=None, n_people=None,
                 save_as="classic_mem/3_first_recall"):
    """
    Which position is said first.

    In:  mean       one value per list position

    Optional, each drawn only if passed:
         error      error bar at every position
         n_people   adds "N people." under the graph
    """
    curve(mean.index, mean, error,
          title="Which word is said first",
          xlabel="position of the word in the list",
          ylabel="share of lists that start with it",
          xticks=mean.index, ylim=(0, 0.5),
          note=_who(n_people, error),
          save_as=save_as)


def lag_crp(mean, error=None, n_people=None, close_up=4,
            save_as="classic_mem/4_lag_crp"):
    """
    Where the next recalled word comes from. Two panels:
    every lag on the left, lags within `close_up` on the right.

    In:  mean       one value per lag (lag 0 empty, which breaks the line)

    Optional, each drawn only if passed:
         error      error bar at every lag
         n_people   adds "N people." under the graph
    """
    near = [lag for lag in mean.index if abs(lag) <= close_up]
    highest = mean.max() if error is None else (mean + error).max()
    top = max(0.4, float(highest) * 1.1)

    left, right = new_graph(panels=2, width=6.5)

    curve(mean.index, mean, error, ax=left,
          title="Lag-CRP, every distance",
          xlabel="lag: positions between one recalled word and the next",
          ylabel="chance of that jump",
          xticks=range(-12, 13, 4), ylim=(0, top))

    curve(near, mean[near], None if error is None else error[near], ax=right,
          title=f"Lag-CRP, close-up (within {close_up} positions)",
          xlabel="lag: positions between one recalled word and the next",
          ylabel="chance of that jump",
          xticks=[lag for lag in near if lag != 0], ylim=(0, top),
          note=_who(n_people, error),
          save_as=save_as)
