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

The kinds of graph:

    draw.curve(...)     a line with a dot at every point
    draw.dots(...)      one dot per person, ordered from lowest to highest
    draw.bars(...)      one bar at every x
    draw.scatter(...)   one dot per row, x against y

At the bottom there is one function per finished graph. Each holds that
graph's title, labels and axis limits, and calls one of the four above.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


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
MAGENTA = "#c2338b"

# Each list type keeps its colour in every _by_type graph.
TYPE_COLORS = {"random": BLUE, "temporal": MAGENTA}


# =====================================================================
# STARTING AND SAVING A GRAPH
# =====================================================================

def new_graph(panels=1, width=8, height=5, rows=1):
    """
    Start an empty figure.

    In:  panels   how many graphs side by side
    Out: one axis, or a list of axes when panels is more than 1.

         rows     how many rows of graphs; with more than 1 you get
                  a list of rows, each with its own axes
    """
    fig, axes = plt.subplots(rows, panels, figsize=(width * panels, height * rows))
    if panels == 1 and rows == 1:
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
         filled_label=None, hollow_label=None, order=None, shift=0,
         title=None, xlabel=None, ylabel=None, ylim=None,
         line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw one dot per person, ordered from lowest to highest.

    In:  values   one number per person (a pandas Series named by person)

    Optional, each drawn only if passed:
         hollow         the people to draw as hollow dots
         filled_label   legend text for the filled dots
         hollow_label   legend text for the hollow dots
         order          the people in the order to draw them, instead of
                        lowest to highest (to line up two sets of dots)
         shift          moves every dot sideways (two sets side by side)
         ...and the same extras as curve(): ax, color, title, xlabel, ylabel,
         ylim, line_at, line_label, note, save_as

    Out: the graph (ax).
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    ordered = values.sort_values() if order is None else values.reindex(order)
    x = np.arange(1, len(ordered) + 1) + shift
    is_hollow = ordered.index.isin(hollow if hollow is not None else [])

    # clip_on=False: a dot at exactly 0 is drawn whole, not cut by the axis.
    ax.scatter(x[~is_hollow], ordered[~is_hollow], s=70, color=color, clip_on=False,
               edgecolor="white", linewidth=2, zorder=3, label=filled_label)
    if is_hollow.any():
        ax.scatter(x[is_hollow], ordered[is_hollow], s=55, facecolor="white", clip_on=False,
                   edgecolor=color, linewidth=1.8, zorder=3, label=hollow_label)

    # People have no meaningful position on the x axis, so no numbers there.
    show_legend = filled_label is not None or hollow_label is not None
    _add_extras(ax, title, xlabel, ylabel, [], ylim,
                line_at, line_label, note, show_legend, save_as)
    return ax


# =====================================================================
# BARS
# =====================================================================

def bars(x, y, *, ax=None, color=BLUE, percent=False,
         title=None, xlabel=None, ylabel=None, xticks=None, ylim=None,
         line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw one bar at every x.

    In:  x, y     where each bar stands and how tall it is

    Optional, each drawn only if passed:
         percent   True writes the y axis as percentages (0.25 -> 25%)
         ...and the same extras as curve(): ax, color, title, xlabel, ylabel,
         xticks, ylim, line_at, line_label, note, save_as

    Out: the graph (ax).
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    ax.bar(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
           width=0.72, color=color, zorder=3)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                line_at, line_label, note, False, save_as)
    return ax


# =====================================================================
# ONE DOT PER ROW (A SCATTER)
# =====================================================================

def scatter(x, y, *, ax=None, color=BLUE, limits=None, diagonal=None,
            title=None, xlabel=None, ylabel=None, note=None, save_as=None):
    """
    Draw one dot per row, x against y.
    The dots are see-through, so a crowded place looks darker.

    In:  x, y     one value per dot each

    Optional, each drawn only if passed:
         limits     (lowest, highest) of BOTH axes; makes the graph square
         diagonal   text. Draws the line where y equals x, with this text on it
         ...and ax, color, title, xlabel, ylabel, note, save_as

    Out: the graph (ax).
    """
    if ax is None:
        ax = new_graph(width=6.5, height=6.5)
    _base_look(ax)
    ax.xaxis.grid(True, color=LIGHT, linewidth=1)

    ax.scatter(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
               s=30, color=color, alpha=0.35, linewidth=0, zorder=3)

    if limits is not None:
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_aspect("equal")

    # The diagonal runs corner to corner; its text sits at the top end.
    if diagonal is not None:
        low = max(ax.get_xlim()[0], ax.get_ylim()[0])
        high = min(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color=DARK, linewidth=1.2,
                linestyle=(0, (6, 4)), zorder=4)
        ax.annotate(diagonal, xy=(high, high), xytext=(-34, -10),
                    textcoords="offset points", color=DARK, fontsize=10,
                    ha="right", va="top")

    _add_extras(ax, title, xlabel, ylabel, None, None,
                None, None, note, False, save_as)
    return ax


# =====================================================================
# ONE MORE LINE ON A GRAPH THAT IS ALREADY DRAWN
# =====================================================================

def add_line(ax, at, label=None, color=GREY):
    """
    Add a dashed horizontal line. Use it for a second line:
    curve(), dots() and bars() draw their first one themselves (line_at).

    In:  ax      the graph to draw on
         at      the height of the line
         label   text on the line (optional)
         color   colour of the line (the text stays grey)
    """
    ax.axhline(at, color=color, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    if label is not None:
        ax.text(0.01, at, label, transform=ax.get_yaxis_transform(),
                color=GREY, fontsize=10, va="bottom")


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


# =====================================================================
# THE NUMBER MEMORY GRAPHS  (one function per graph)
# =====================================================================

def error_histogram(share, outside=None, note=None,
                    save_as="numbers_mem/1_spoken_number_error"):
    """
    How far off the spoken numbers were. Two panels: every bar on the left,
    the same bars without the "exactly right" one on the right.

    In:  share     one value per error (-20 ... +20); the value at 0 is
                   the share of numbers that were exactly right

    Optional, each drawn only if passed:
         outside   the share off by more than the graph shows; adds a sentence
         note      small text under the graph (who and how much is in it)
    """
    misses = share.drop(0)
    furthest = int(share.index.max())
    ticks = range(-furthest, furthest + 1, 5)

    under = [note]
    if outside is not None:
        under.append(f"Not shown: {outside:.1%} of the numbers were off by more than {furthest}.")
    under = [text for text in under if text is not None]

    left, right = new_graph(panels=2, width=6.5)

    bars(share.index, share, ax=left, percent=True,
         title="How far off was each spoken number?",
         xlabel="number said minus the true tip",
         ylabel="share of all spoken numbers",
         xticks=ticks, ylim=(0, 1))
    left.text(1.2, share[0], f"exactly right: {share[0]:.0%}",
              color=DARK, fontsize=10, va="center")

    bars(misses.index, misses, ax=right, percent=True,
         title='The same, without the "exactly right" bar',
         xlabel="number said minus the true tip",
         ylabel="share of all spoken numbers",
         xticks=ticks,
         note="\n".join(under) if under else None,
         save_as=save_as)


def share_exact(per_person, too_few=None, average=None,
                save_as="numbers_mem/2_share_exactly_right"):
    """
    One dot per person: how often their spoken number was exactly right.

    In:  per_person   one share per person

    Optional, each drawn only if passed:
         too_few      the people to draw hollow (too few lists)
         average      a dashed line at this height
    """
    has_hollow = too_few is not None and len(too_few) > 0

    dots(per_person, hollow=too_few,
         filled_label="enough lists (in the average)" if has_hollow else None,
         hollow_label="too few lists" if has_hollow else None,
         title="Spoken numbers exactly right, one dot per person",
         xlabel="people, ordered from lowest to highest",
         ylabel="share of their spoken numbers that were exactly right",
         ylim=(0, 1.05),
         line_at=average,
         line_label=None if average is None else f"average of the filled dots: {average:.2f}",
         save_as=save_as)


def typed_vs_true(true_average, typed_average, note=None,
                  save_as="numbers_mem/3_typed_vs_true_average"):
    """
    One dot per list: the typed average against the true average.
    A dot on the diagonal is a list where the person typed it exactly.

    In:  true_average, typed_average   one value per list each

    Optional, drawn only if passed:
         note   small text under the graph (who and how much is in it)
    """
    scatter(true_average, typed_average,
            limits=(0, 50), diagonal="perfect",
            title="Typed average against the true average, one dot per list",
            xlabel="true average tip of the list",
            ylabel="average the person typed",
            note=note,
            save_as=save_as)


def typed_error(per_person, too_few=None, average=None, benchmark=None,
                benchmark_label="typing 25 after every list",
                save_as="numbers_mem/4_typed_average_error"):
    """
    One dot per person: how far off their typed averages were.
    Lower is better here.

    In:  per_person   one number per person (average miss, in tip points)

    Optional, each drawn only if passed:
         too_few           the people to draw hollow (too few lists)
         average           a dashed grey line at this height
         benchmark         a dashed orange line at this height
         benchmark_label   the text on the orange line
    """
    has_hollow = too_few is not None and len(too_few) > 0
    highest = max(value for value in [per_person.max(), benchmark] if value is not None)

    ax = dots(per_person, hollow=too_few,
              filled_label="enough lists (in the average)" if has_hollow else None,
              hollow_label="too few lists" if has_hollow else None,
              title="How far off the typed average was, one dot per person",
              xlabel="people, ordered from most to least accurate",
              ylabel="average miss, in tip points (lower = more accurate)",
              ylim=(0, float(highest) * 1.15),
              line_at=average,
              line_label=None if average is None else f"average of the filled dots: {average:.1f}")

    if benchmark is not None:
        add_line(ax, benchmark, f"{benchmark_label}: {benchmark:.1f}", color=ORANGE)
    if save_as is not None:
        save(ax, save_as)


# =====================================================================
# THE NUMBER MEMORY GRAPHS, RANDOM AGAINST TEMPORAL LISTS
# =====================================================================

def _dots_by_type(per_person, too_few, average, digits, **extras):
    """
    Two joined dots per person: random lists on the left, temporal on the right.
    A line going up means a higher value on temporal lists.

    In:  per_person   one row per person, one column per list type
         too_few      the people to draw hollow, or None
         average      one value per list type (dashed lines), or None
         digits       decimals of the averages in the legend
         extras       title, xlabel, ylabel, ylim, note: passed on to dots()

    Out: the graph (ax).
    """
    ax = new_graph(width=10)
    order = per_person.mean(axis=1).sort_values().index
    x = np.arange(1, len(order) + 1)
    side = {"random": -0.2, "temporal": 0.2}

    pairs = per_person.loc[order]
    ax.plot([x + side["random"], x + side["temporal"]], [pairs["random"], pairs["temporal"]],
            color=GREY, linewidth=1.2, zorder=2)

    for list_type, color in TYPE_COLORS.items():
        label = f"{list_type} lists"
        if average is not None:
            label += f" (average {average[list_type]:.{digits}f})"
            add_line(ax, average[list_type], color=color)
        dots(per_person[list_type], hollow=too_few, ax=ax, color=color,
             order=order, shift=side[list_type],
             filled_label=label, hollow_label=f"{list_type}, too few lists", **extras)
    return ax


def error_histogram_by_type(share, outside=None, note=None,
                            save_as="numbers_mem/1_spoken_number_error_by_type"):
    """
    error_histogram() with one row of panels per list type, on the same scale.

    In:  share     one row per error (-20 ... +20), one column per list type

    Optional, each drawn only if passed:
         outside   per list type, the share off by more than the graph shows
         note      small text under the graph (who and how much is in it)
    """
    misses = share.drop(0)
    furthest = int(share.index.max())
    ticks = range(-furthest, furthest + 1, 5)

    top = float(misses.max().max()) * 1.1

    under = [note]
    if outside is not None:
        each = ", ".join(f"{outside[list_type]:.1%} of {list_type}" for list_type in TYPE_COLORS)
        under.append(f"Not shown, off by more than {furthest}: {each} numbers.")
    under = [text for text in under if text is not None]

    rows = new_graph(panels=2, width=6.5, height=4.5, rows=len(TYPE_COLORS))

    for (left, right), (list_type, color) in zip(rows, TYPE_COLORS.items()):
        exact = share.loc[0, list_type]

        bars(share.index, share[list_type], ax=left, color=color, percent=True,
             title=f"{list_type.capitalize()} lists: how far off was each number?",
             xlabel="number said minus the true tip",
             ylabel=f"share of numbers, {list_type} lists",
             xticks=ticks, ylim=(0, 1))
        left.text(1.2, exact, f"exactly right: {exact:.1%}",
                  color=DARK, fontsize=10, va="center")

        bars(misses.index, misses[list_type], ax=right, color=color, percent=True,
             title='The same, without the "exactly right" bar',
             xlabel="number said minus the true tip",
             ylabel=f"share of numbers, {list_type} lists",
             xticks=ticks, ylim=(0, top))

    # The note goes under the last panel only.
    _add_extras(right, None, "number said minus the true tip", None, None, None,
                None, None, "\n".join(under) if under else None, False, save_as)


def share_exact_by_type(per_person, too_few=None, average=None, note=None,
                        save_as="numbers_mem/2_share_exactly_right_by_type"):
    """
    share_exact() with two joined dots per person, one per list type.

    In:  per_person   one row per person, one column per list type

    Optional, each drawn only if passed:
         too_few      the people to draw hollow (too few lists)
         average      one value per list type: a dashed line in its colour
         note         small text under the graph
    """
    ax = _dots_by_type(per_person, too_few, average, digits=3,
                       title="Spoken numbers exactly right, random against temporal lists",
                       xlabel="people, ordered from lowest to highest",
                       ylabel="share of their spoken numbers that were exactly right",
                       ylim=(0, 1.05), note=note)
    if save_as is not None:
        save(ax, save_as)


def typed_vs_true_by_type(true_average, typed_average, note=None,
                          save_as="numbers_mem/3_typed_vs_true_average_by_type"):
    """
    typed_vs_true() with one panel per list type.

    In:  true_average, typed_average   one value per list each,
                                       labelled by list type

    Optional, drawn only if passed:
         note   small text under the graph (who and how much is in it)
    """
    panels = new_graph(panels=len(TYPE_COLORS), width=6.5, height=7.2)

    for ax, (list_type, color) in zip(panels, TYPE_COLORS.items()):
        scatter(true_average[list_type], typed_average[list_type], ax=ax, color=color,
                limits=(0, 50), diagonal="perfect",
                title=f"{list_type.capitalize()} lists: typed against true average",
                xlabel="true average tip of the list",
                ylabel="average the person typed")

    # The note goes under the last panel only.
    _add_extras(ax, None, "true average tip of the list", None, None, None,
                None, None, note, False, save_as)


def typed_error_by_type(per_person, too_few=None, average=None, benchmark=None,
                        benchmark_label="typing 25 after every list", note=None,
                        save_as="numbers_mem/4_typed_average_error_by_type"):
    """
    typed_error() with two joined dots per person, one per list type.

    In:  per_person   one row per person, one column per list type

    Optional, each drawn only if passed:
         too_few           the people to draw hollow (too few lists)
         average           one value per list type: a dashed line in its colour
         benchmark         a dashed orange line at this height
         benchmark_label   the text on the orange line
         note              small text under the graph
    """
    highest = max(value for value in [per_person.max().max(), benchmark] if value is not None)

    ax = _dots_by_type(per_person, too_few, average, digits=2,
                       title="How far off the typed average was, random against temporal lists",
                       xlabel="people, ordered from most to least accurate",
                       ylabel="average miss, in tip points (lower = more accurate)",
                       ylim=(0, float(highest) * 1.25), note=note)

    if benchmark is not None:
        add_line(ax, benchmark, f"{benchmark_label}: {benchmark:.1f}", color=ORANGE)
    if save_as is not None:
        save(ax, save_as)
