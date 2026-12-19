"""Drawing and styling for the VCFROP figures. Nothing in here calculates anything."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


# --- Settings ---

OUTPUT_DIR = "figures"
FIGURE_FORMATS = ["png"]        # add "pdf" here to also save a PDF of every graph

# These formats are saved with a see-through background, to lay over a slide.
# The others get the BACKGROUND colour. [] = every format gets BACKGROUND.
TRANSPARENT_FORMATS = ["png"]

# Size of every classic memory graph, in inches. Smaller = more compact.
# The text keeps its size, so a smaller graph is also easier to read on a slide.
CLASSIC_WIDTH = 5.6
CLASSIC_HEIGHT = 3.6

# Room around the plot area of a classic graph, in inches: left, right, bottom, top.
# The room is the same in every classic graph, so their plot areas are too.
CLASSIC_MARGINS = (0.8, 0.15, 0.55, 0.15)

# Colours of the data.
YELLOW = "#f9f07c"       # the main colour, and random lists
BLUE = "#5e8ceb"         # temporal lists
WHITE = "#edeceb"        # titles, and whatever is neither random nor temporal

# Colours of everything around the data.
BACKGROUND = "#000000"
TEXT = "#eee8a2"         # axis labels, legends, text on the graph
DIM = "#b4b07e"          # axis lines, dashed lines
GRID = "#eee8a22b"       # TEXT, almost see-through (the last two digits), so it shows on any dark slide

TYPE_COLORS = {"random": YELLOW, "temporal": BLUE}
TYPE_MARKERS = {"random": "o", "temporal": "s"}
TYPE_LINES = {"random": ":", "temporal": "--"}


# --- Starting and saving a graph ---

def new_graph(panels=1, width=8, height=5, rows=1):
    """
    Start an empty figure.

    panels: how many graphs side by side
    rows: how many rows of graphs

    Returns one axis, or a list of axes when panels > 1.
    With more than 1 row: a list of rows, each with its own axes.
    """
    fig, axes = plt.subplots(rows, panels, figsize=(width * panels, height * rows))
    if panels == 1 and rows == 1:
        return axes
    return list(axes)


def new_classic_graph(panels=1):
    """Start an empty classic memory figure."""
    left, right, bottom, top = CLASSIC_MARGINS
    box_width = CLASSIC_WIDTH - left - right
    box_height = CLASSIC_HEIGHT - bottom - top
    full_width = CLASSIC_WIDTH * panels

    fig = plt.figure(figsize=(full_width, CLASSIC_HEIGHT))
    axes = []
    for number in range(panels):
        # add_axes takes shares of the figure, not inches: x, y, width, height.
        axes.append(fig.add_axes([(number * CLASSIC_WIDTH + left) / full_width,
                                  bottom / CLASSIC_HEIGHT,
                                  box_width / full_width,
                                  box_height / CLASSIC_HEIGHT]))

    fig.fixed_layout = True      # tells save() to leave the layout as it is
    return axes[0] if panels == 1 else axes


def save(ax, name):
    """
    Write the figure that `ax` belongs to, in every format of FIGURE_FORMATS.

    name: file name without extension. It can include a folder:
    "classic_mem/1_recall" -> figures/classic_mem/1_recall.png
    """
    path = Path(OUTPUT_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = ax.figure

    # tight_layout fits the plot area around the labels, so its size changes
    # from graph to graph. Classic graphs keep the layout they were started with.
    if not getattr(fig, "fixed_layout", False):
        fig.tight_layout()
    for extension in FIGURE_FORMATS:
        see_through = extension in TRANSPARENT_FORMATS
        fig.savefig(f"{path}.{extension}", dpi=200,
                    facecolor="none" if see_through else BACKGROUND)
    plt.close(fig)


# --- The shared look and the optional extras ---

def _base_look(ax):
    """The look every graph gets: dark background, faint grid, no box."""
    ax.figure.set_facecolor(BACKGROUND)
    ax.set_facecolor("none")
    ax.tick_params(colors=DIM, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(DIM)


def _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                line_at, line_label, note, show_legend, save_as):
    """Add each extra that was passed. Anything left as None is skipped."""
    if title is not None:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=WHITE)

    if xlabel is not None or note is not None:
        lines = [text for text in [xlabel, note] if text is not None]
        ax.set_xlabel("\n".join(lines), color=TEXT)

    if ylabel is not None:
        ax.set_ylabel(ylabel, color=TEXT)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if ylim is not None:
        ax.set_ylim(*ylim)

    if line_at is not None:
        ax.axhline(line_at, color=DIM, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        if line_label is not None:
            ax.text(0.01, line_at, line_label, transform=ax.get_yaxis_transform(),
                    color=TEXT, fontsize=10, va="bottom")

    if show_legend:
        ax.legend(frameon=False, loc="best", labelcolor=TEXT)
    if save_as is not None:
        save(ax, save_as)


# --- A curve ---

def curve(x, y, error=None, *, ax=None, label=None, color=YELLOW,
          marker="o", line="-", size=8,
          title=None, xlabel=None, ylabel=None, xticks=None, ylim=None,
          line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw a line with a dot at every point.

    x, y: the points. A missing value (NaN) in y breaks the line there.
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if error is not None:
        ax.errorbar(x, y, yerr=np.asarray(error, dtype=float), color=color,
                    linewidth=0, elinewidth=1.5, alpha=0.6, zorder=2)

    ax.plot(x, y, color=color, linewidth=2, linestyle=line, zorder=3, label=label,
            marker=marker, markersize=size, markeredgecolor=BACKGROUND, markeredgewidth=1.2)

    _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                line_at, line_label, note, label is not None, save_as)
    return ax


# --- One dot per person ---

def dots(values, hollow=None, *, ax=None, color=YELLOW, marker="o", size=70,
         filled_label=None, hollow_label=None, order=None, shift=0,
         title=None, xlabel=None, ylabel=None, ylim=None,
         line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw one dot per person, ordered from lowest to highest.

    values: one number per person (a pandas Series named by person)
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    ordered = values.sort_values() if order is None else values.reindex(order)
    x = np.arange(1, len(ordered) + 1) + shift
    is_hollow = ordered.index.isin(hollow if hollow is not None else [])

    # clip_on=False: a dot at exactly 0 is drawn whole, not cut by the axis.
    ax.scatter(x[~is_hollow], ordered[~is_hollow], s=size, color=color, marker=marker,
               edgecolor=BACKGROUND, linewidth=1.2, clip_on=False, zorder=3, label=filled_label)
    if is_hollow.any():
        ax.scatter(x[is_hollow], ordered[is_hollow], s=size * 0.7, facecolor=BACKGROUND, marker=marker,
                   edgecolor=color, linewidth=1.6, clip_on=False, zorder=3, label=hollow_label)

    show_legend = filled_label is not None or hollow_label is not None
    _add_extras(ax, title, xlabel, ylabel, [], ylim,
                line_at, line_label, note, show_legend, save_as)
    return ax


# --- Bars ---

def bars(x, y, *, ax=None, color=YELLOW, percent=False,
         title=None, xlabel=None, ylabel=None, xticks=None, ylim=None,
         line_at=None, line_label=None, note=None, save_as=None):
    """
    Draw one bar at every x.

    x, y: where each bar stands and how tall it is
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


# --- One dot per row (a scatter) ---

def scatter(x, y, *, ax=None, color=YELLOW, limits=None, diagonal=None,
            title=None, xlabel=None, ylabel=None, note=None, save_as=None):
    """
    Draw one dot per row, x against y.
    The dots are see-through, so a crowded place looks brighter.

    x, y: one value per dot each
    """
    if ax is None:
        ax = new_graph(width=6.5, height=6.5)
    _base_look(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=1)

    ax.scatter(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
               s=30, color=color, alpha=0.5, linewidth=0, zorder=3)

    if limits is not None:
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_aspect("equal")

    if diagonal is not None:
        low = max(ax.get_xlim()[0], ax.get_ylim()[0])
        high = min(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color=DIM, linewidth=1.2,
                linestyle=(0, (6, 4)), zorder=4)
        ax.annotate(diagonal, xy=(high, high), xytext=(-34, -10),
                    textcoords="offset points", color=TEXT, fontsize=10,
                    ha="right", va="top")

    _add_extras(ax, title, xlabel, ylabel, None, None,
                None, None, note, False, save_as)
    return ax


# --- One dot per person, x against y ---

def person_scatter(x, y, hollow=None, *, ax=None, color=YELLOW, marker="o",
                   filled_label=None, hollow_label=None,
                   title=None, xlabel=None, ylabel=None, xlim=None, ylim=None,
                   note=None, save_as=None):
    """
    Draw one dot per person, x against y.

    x, y: one number per person each (pandas Series named by person)
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=1)

    y = y.reindex(x.index)
    is_hollow = x.index.isin(hollow if hollow is not None else [])

    ax.scatter(x[~is_hollow], y[~is_hollow], s=70, color=color, marker=marker,
               edgecolor=BACKGROUND, linewidth=1.2, clip_on=False, zorder=3, label=filled_label)
    if is_hollow.any():
        ax.scatter(x[is_hollow], y[is_hollow], s=50, facecolor=BACKGROUND, marker=marker,
                   edgecolor=color, linewidth=1.6, clip_on=False, zorder=3, label=hollow_label)

    if xlim is not None:
        ax.set_xlim(*xlim)

    show_legend = filled_label is not None or hollow_label is not None
    _add_extras(ax, title, xlabel, ylabel, None, ylim,
                None, None, note, show_legend, save_as)
    return ax


# --- Stacked bars ---

def stacked_bars(parts, *, ax=None, colors=None, striped=None, legend=False,
                 title=None, xlabel=None, ylabel=None, xticks=None, ylim=None,
                 note=None, save_as=None):
    """
    Draw one bar per row of a table, cut into parts.

    parts: a table, one row per bar, one column per part of the bar.
    The first column is drawn at the bottom.
    """
    if ax is None:
        ax = new_graph()
    _base_look(ax)

    x = np.asarray(parts.index, dtype=float)
    bottom = np.zeros(len(parts))

    for number, column in enumerate(parts.columns):
        height = parts[column].to_numpy(dtype=float)
        ax.bar(x, height, bottom=bottom, width=0.8, label=column,
               color=None if colors is None else colors[number],
               hatch="////" if striped is not None and column in striped else None,
               edgecolor=BACKGROUND, linewidth=0.8, zorder=3)
        bottom = bottom + height

    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, labelcolor=TEXT,
                  loc="center left", bbox_to_anchor=(1.02, 0.5))

    _add_extras(ax, title, xlabel, ylabel, xticks, ylim,
                None, None, note, False, save_as)
    return ax


# --- One more line on a graph that is already drawn ---

def add_line(ax, at, label=None, color=DIM):
    """
    Add a dashed horizontal line. Use it for a second line:
    curve(), dots() and bars() draw their first one themselves (line_at).

    ax: the graph to draw on
    at: the height of the line
    label: text on the line (optional)
    color: colour of the line (the text keeps its own colour)
    """
    ax.axhline(at, color=color, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    if label is not None:
        ax.text(0.01, at, label, transform=ax.get_yaxis_transform(),
                color=TEXT, fontsize=10, va="bottom")


# --- The classic memory graphs ---
# No titles and no text under these graphs: the slide says what they are.
# All of them are started with new_classic_graph(), so all have the same size.

def recall_probability(per_person, too_few=None, average=None,
                       save_as="classic_mem/1_recall_probability"):
    """
    One dot per person.

    per_person: one recall probability per person
    """
    has_hollow = too_few is not None and len(too_few) > 0

    dots(per_person, hollow=too_few, ax=new_classic_graph(),
         filled_label="enough lists (in the averaged curves)" if has_hollow else None,
         hollow_label="too few lists" if has_hollow else None,
         xlabel="Subjects, one dot per person",
         ylabel="Recall Probability",
         ylim=(0, 1),
         line_at=average,
         line_label=None if average is None else f"{average:.2f}",
         save_as=save_as)


def serial_position_curve(mean, error=None,
                          save_as="classic_mem/2_serial_position_curve"):
    """
    Recall by position in the list.

    mean: one value per list position
    """
    curve(mean.index, mean, error, ax=new_classic_graph(),
          xlabel="position of the word in the list",
          ylabel="share of lists in which it was recalled",
          xticks=mean.index, ylim=(0, 1),
          save_as=save_as)


def first_recall(mean, error=None,
                 save_as="classic_mem/3_first_recall"):
    """
    Which position is said first.

    mean: one value per list position
    """
    curve(mean.index, mean, error, ax=new_classic_graph(),
          xlabel="position of the word in the list",
          ylabel="share of lists that start with it",
          xticks=mean.index, ylim=(0, 0.5),
          save_as=save_as)


def lag_crp(mean, error=None, close_up=4,
            save_as="classic_mem/4_lag_crp"):
    """
    Where the next recalled word comes from. Two panels:
    every lag on the left, lags within `close_up` on the right.

    mean: one value per lag (lag 0 empty, which breaks the line)
    """
    near = [lag for lag in mean.index if abs(lag) <= close_up]
    highest = mean.max() if error is None else (mean + error).max()
    top = max(0.4, float(highest) * 1.1)

    left, right = new_classic_graph(panels=2)

    curve(mean.index, mean, error, ax=left,
          xlabel="lag: positions between one recalled word and the next",
          ylabel="chance of that jump",
          xticks=range(-12, 13, 4), ylim=(0, top))

    curve(near, mean[near], None if error is None else error[near], ax=right,
          xlabel="lag, close-up",
          ylabel="chance of that jump",
          xticks=[lag for lag in near if lag != 0], ylim=(0, top),
          save_as=save_as)


# --- The classic memory graphs, random against temporal lists ---

def _curves_by_type(mean, error, ax, nudge=0.12, **extras):
    """
    Two lines on one graph: random lists and temporal lists.

    mean, error: tables: one row per x, one column per list type (error can be None)
    ax: the graph to draw on
    nudge: how far each line is moved sideways, so the error bars don't overlap
    extras: xlabel, ylabel, xticks, ylim, size: passed on to curve()
    """
    x = np.asarray(mean.index, dtype=float)

    for list_type, side in [("random", -nudge), ("temporal", nudge)]:
        curve(x + side, mean[list_type], None if error is None else error[list_type], ax=ax,
              label=f"{list_type} lists", color=TYPE_COLORS[list_type],
              marker=TYPE_MARKERS[list_type], line=TYPE_LINES[list_type], **extras)

    return ax


def recall_probability_by_type(per_person, too_few=None, average=None,
                               save_as="classic_mem/1_recall_probability_by_type"):
    """
    recall_probability() with two joined dots per person, one per list type.

    per_person: one row per person, one column per list type
    """
    ax = _dots_by_type(per_person, too_few, average, digits=2,
                       ax=new_classic_graph(), size=36,
                       xlabel="Subjects, two joined dots per person",
                       ylabel="Recall Probability",
                       ylim=(0, 1))
    if save_as is not None:
        save(ax, save_as)


def serial_position_curve_by_type(mean, error=None,
                                  save_as="classic_mem/2_serial_position_curve_by_type"):
    """
    serial_position_curve() with one line per list type.

    mean: one row per list position, one column per list type
    """
    ax = _curves_by_type(mean, error, ax=new_classic_graph(),
                         xlabel="position of the word in the list",
                         ylabel="share of lists in which it was recalled",
                         xticks=mean.index, ylim=(0, 1))
    if save_as is not None:
        save(ax, save_as)


def first_recall_by_type(mean, error=None,
                         save_as="classic_mem/3_first_recall_by_type"):
    """
    first_recall() with one line per list type.

    mean: one row per list position, one column per list type
    """
    highest = mean.max().max() if error is None else (mean + error).max().max()

    ax = _curves_by_type(mean, error, ax=new_classic_graph(),
                         xlabel="position of the word in the list",
                         ylabel="share of lists that start with it",
                         xticks=mean.index, ylim=(0, max(0.5, float(highest) * 1.1)))
    if save_as is not None:
        save(ax, save_as)


def lag_crp_by_type(mean, error=None, close_up=4,
                    save_as="classic_mem/4_lag_crp_by_type"):
    """
    lag_crp() with one line per list type. The same two panels:
    every lag on the left, lags within `close_up` on the right.

    mean: one row per lag (lag 0 empty), one column per list type
    """
    near = [lag for lag in mean.index if abs(lag) <= close_up]
    highest = mean.max().max() if error is None else (mean + error).max().max()
    top = max(0.4, float(highest) * 1.1)

    left, right = new_classic_graph(panels=2)

    _curves_by_type(mean, error, ax=left, size=6,
                    xlabel="lag: positions between one recalled word and the next",
                    ylabel="chance of that jump",
                    xticks=range(-12, 13, 4), ylim=(0, top))

    _curves_by_type(mean.loc[near], None if error is None else error.loc[near], ax=right,
                    xlabel="lag, close-up",
                    ylabel="chance of that jump",
                    xticks=[lag for lag in near if lag != 0], ylim=(0, top))

    if save_as is not None:
        save(right, save_as)


# --- The number memory graphs ---
# No titles on these graphs: the slide says what they are.

def error_histogram(share, outside=None, note=None,
                    save_as="numbers_mem/1_spoken_number_error"):
    """
    How far off the spoken numbers were. Two panels: every bar on the left,
    the same bars without the "exactly right" one on the right.

    share: one value per error (-20 ... +20); the value at 0 is the share
    of numbers that were exactly right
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
         xlabel="number said minus the true tip",
         ylabel="share of all spoken numbers",
         xticks=ticks, ylim=(0, 1))
    left.text(1.2, share[0], f"exactly right: {share[0]:.0%}",
              color=TEXT, fontsize=10, va="center")

    bars(misses.index, misses, ax=right, percent=True,
         xlabel="number said minus the true tip",
         ylabel="share of all spoken numbers",
         xticks=ticks,
         note="\n".join(under) if under else None,
         save_as=save_as)


def share_exact(per_person, too_few=None, average=None,
                save_as="numbers_mem/2_share_exactly_right"):
    """
    One dot per person: how often their spoken number was exactly right.

    per_person: one share per person
    """
    has_hollow = too_few is not None and len(too_few) > 0

    dots(per_person, hollow=too_few,
         filled_label="enough lists (in the average)" if has_hollow else None,
         hollow_label="too few lists" if has_hollow else None,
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

    true_average, typed_average: one value per list each
    """
    scatter(true_average, typed_average,
            limits=(0, 50), diagonal="perfect",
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

    per_person: one number per person (average miss, in tip points)
    """
    has_hollow = too_few is not None and len(too_few) > 0
    highest = max(value for value in [per_person.max(), benchmark] if value is not None)

    ax = dots(per_person, hollow=too_few,
              filled_label="enough lists (in the average)" if has_hollow else None,
              hollow_label="too few lists" if has_hollow else None,
              xlabel="people, ordered from most to least accurate",
              ylabel="average miss, in tip points (lower = more accurate)",
              ylim=(0, float(highest) * 1.15),
              line_at=average,
              line_label=None if average is None else f"average of the filled dots: {average:.1f}")

    if benchmark is not None:
        add_line(ax, benchmark, f"{benchmark_label}: {benchmark:.1f}", color=WHITE)
    if save_as is not None:
        save(ax, save_as)


# --- The number memory graphs, random against temporal lists ---

def _dots_by_type(per_person, too_few, average, digits, ax=None, **extras):
    """
    Two joined dots per person: random lists on the left, temporal on the right.
    A line going up means a higher value on temporal lists.

    per_person: one row per person, one column per list type
    too_few: the people to draw hollow, or None
    average: one value per list type (dashed lines), or None
    digits: decimals of the averages in the legend
    ax: draw on this graph instead of a new one
    extras: title, xlabel, ylabel, ylim, note, size: passed on to dots()
    """
    if ax is None:
        ax = new_graph(width=10)
    order = per_person.mean(axis=1).sort_values().index
    x = np.arange(1, len(order) + 1)
    side = {"random": -0.2, "temporal": 0.2}

    pairs = per_person.loc[order]
    ax.plot([x + side["random"], x + side["temporal"]], [pairs["random"], pairs["temporal"]],
            color=DIM, linewidth=1.2, alpha=0.6, zorder=2)

    for list_type, color in TYPE_COLORS.items():
        label = f"{list_type} lists"
        if average is not None:
            label += f" (average {average[list_type]:.{digits}f})"
            add_line(ax, average[list_type], color=color)
        dots(per_person[list_type], hollow=too_few, ax=ax, color=color,
             marker=TYPE_MARKERS[list_type],
             order=order, shift=side[list_type],
             filled_label=label, hollow_label=f"{list_type}, too few lists", **extras)
    return ax


def error_histogram_by_type(share, outside=None, note=None,
                            save_as="numbers_mem/1_spoken_number_error_by_type"):
    """
    error_histogram() with one row of panels per list type, on the same scale.

    share: one row per error (-20 ... +20), one column per list type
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
             xlabel="number said minus the true tip",
             ylabel=f"share of numbers, {list_type} lists",
             xticks=ticks, ylim=(0, 1))
        left.text(1.2, exact, f"exactly right: {exact:.1%}",
                  color=TEXT, fontsize=10, va="center")

        bars(misses.index, misses[list_type], ax=right, color=color, percent=True,
             xlabel="number said minus the true tip",
             ylabel=f"share of numbers, {list_type} lists",
             xticks=ticks, ylim=(0, top))

    _add_extras(right, None, "number said minus the true tip", None, None, None,
                None, None, "\n".join(under) if under else None, False, save_as)


def share_exact_by_type(per_person, too_few=None, average=None, note=None,
                        save_as="numbers_mem/2_share_exactly_right_by_type"):
    """
    share_exact() with two joined dots per person, one per list type.

    per_person: one row per person, one column per list type
    """
    ax = _dots_by_type(per_person, too_few, average, digits=3,
                       xlabel="people, ordered from lowest to highest",
                       ylabel="share of their spoken numbers that were exactly right",
                       ylim=(0, 1.05), note=note)
    if save_as is not None:
        save(ax, save_as)


def typed_vs_true_by_type(true_average, typed_average, note=None,
                          save_as="numbers_mem/3_typed_vs_true_average_by_type"):
    """
    typed_vs_true() with one panel per list type.

    true_average, typed_average: one value per list each, labelled by list type
    """
    panels = new_graph(panels=len(TYPE_COLORS), width=6.5, height=6.3)

    for ax, (list_type, color) in zip(panels, TYPE_COLORS.items()):
        scatter(true_average[list_type], typed_average[list_type], ax=ax, color=color,
                limits=(0, 50), diagonal="perfect",
                xlabel="true average tip of the list",
                ylabel=f"average the person typed, {list_type} lists")

    _add_extras(ax, None, "true average tip of the list", None, None, None,
                None, None, note, False, save_as)


def typed_error_by_type(per_person, too_few=None, average=None, benchmark=None,
                        benchmark_label="typing 25 after every list", note=None,
                        save_as="numbers_mem/4_typed_average_error_by_type"):
    """
    typed_error() with two joined dots per person, one per list type.

    per_person: one row per person, one column per list type
    """
    highest = max(value for value in [per_person.max().max(), benchmark] if value is not None)

    ax = _dots_by_type(per_person, too_few, average, digits=2,
                       xlabel="people, ordered from most to least accurate",
                       ylabel="average miss, in tip points (lower = more accurate)",
                       ylim=(0, float(highest) * 1.25), note=note)

    if benchmark is not None:
        add_line(ax, benchmark, f"{benchmark_label}: {benchmark:.1f}", color=WHITE)
    if save_as is not None:
        save(ax, save_as)


# --- The number error graphs ---

# Colours of the stacked bars, from the bottom of the bar up:
# right, three sizes of wrong (light to dark blue), no number, not recalled.
OUTCOME_COLORS = [YELLOW, "#b9cffb", BLUE, "#2f57b0", "#a3a08a", "#55554e"]


# Colours of the three versions of "right" when they share one graph:
# exactly right, off by 3 at most, off by 10 at most.
# The same yellow, light blue and blue as in the stacked bars above, so
# "exactly right" and each size of miss look the same in both graphs.
WITHIN_COLORS = {0: OUTCOME_COLORS[0], 3: OUTCOME_COLORS[1], 10: OUTCOME_COLORS[2]}


def _who(n_people, error):
    """The small line under a curve: who is in it and what the bars mean."""
    if n_people is None:
        return None
    text = f"{n_people} people."
    if error is not None:
        text += " Vertical bars = standard error across people."
    return text


def _right(within):
    """The words for one version of "right"."""
    if within == 0:
        return "exactly right", "exact"
    return f"off by {within} at most", f"within_{within}"


def _all_and_by_type(mean, error, title, xlabel, ylabel, note, save_as):
    """
    The shape shared by the number error curves. Two panels:
    all lists on the left, random against temporal lists on the right.

    mean, error: tables with the columns "all lists", "random", "temporal"
    """
    x = np.asarray(mean.index, dtype=float)
    if error is None:
        error = {"all lists": None, "random": None, "temporal": None}

    left, right = new_graph(panels=2, width=6.5)

    curve(x, mean["all lists"], error["all lists"], ax=left, color=WHITE,
          title=f"{title}: all lists",
          xlabel=xlabel, ylabel=ylabel, xticks=mean.index, ylim=(0, 1.05))

    curve(x - 0.12, mean["random"], error["random"], ax=right, label="random lists",
          color=TYPE_COLORS["random"], marker=TYPE_MARKERS["random"], line=TYPE_LINES["random"])
    curve(x + 0.12, mean["temporal"], error["temporal"], ax=right, label="temporal lists",
          color=TYPE_COLORS["temporal"], marker=TYPE_MARKERS["temporal"], line=TYPE_LINES["temporal"],
          title=f"{title}: random against temporal",
          xlabel=xlabel, ylabel=ylabel, xticks=mean.index, ylim=(0, 1.05),
          note=note)

    right.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    if save_as is not None:
        save(right, save_as)


def _right_together(mean, error, xlabel, save_as):
    """
    The versions of "right" as lines on one graph, all lists.
    The lines never cross: a number that is exactly right is also off by 3
    at most, so a looser version is always the higher line.

    mean, error: tables, one row per x, one column per version of "right"
    (0, 3, 10). error can be None.
    """
    ax = new_graph(width=7, height=4.2)
    x = np.asarray(mean.index, dtype=float)

    lowest = mean.min().min() if error is None else (mean - error).min().min()
    bottom = 0.5 if lowest > 0.6 else 0

    # The loosest version is drawn first, so the exact line ends up on top.
    # Each line is moved sideways a little, so the error bars stay apart.
    versions = sorted(mean.columns, reverse=True)
    for number, within in enumerate(versions):
        nudge = (number - (len(versions) - 1) / 2) * 0.1
        curve(x + nudge, mean[within], None if error is None else error[within], ax=ax,
              label=_right(within)[0], color=WITHIN_COLORS[within], size=7,
              xlabel=xlabel, ylabel="share of spoken numbers that were right",
              xticks=mean.index, ylim=(bottom, 1.03))

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], ncol=len(versions), frameon=False,
              loc="lower center", labelcolor=TEXT)

    if save_as is not None:
        save(ax, save_as)


def right_by_position_together(mean, error=None, save_as="number_errors/1_by_position"):
    """
    Share of spoken numbers that were right, at each list position.
    One graph, all lists, one line per version of "right".

    mean: table: one row per list position, one column per version of "right" (0, 3, 10)
    """
    _right_together(mean, error, "position of the word in the list", save_as)


def right_by_order_together(mean, error=None, save_as="number_errors/3_by_recall_order"):
    """
    Share of spoken numbers that were right, at each place in the recall.
    One graph, all lists, one line per version of "right".

    mean: table: one row per recall order, one column per version of "right" (0, 3, 10)
    """
    _right_together(mean, error, "recall order (1 = the first word recalled in the list)", save_as)


def right_by_position(mean, error=None, within=0, n_people=None, save_as="auto"):
    """
    Share of spoken numbers that were right, at each list position.
    Two panels: all lists; random against temporal lists.

    mean: table: one row per list position, columns "all lists", "random", "temporal"
    """
    words, tag = _right(within)
    if save_as == "auto":
        save_as = f"number_errors/1_by_position_{tag}"

    _all_and_by_type(mean, error,
                     title=f"Number {words}",
                     xlabel="position of the word in the list",
                     ylabel=f"share of spoken numbers {words}",
                     note=_who(n_people, error),
                     save_as=save_as)


def _outcome_panels(shares, names, leave_out, note, save_as):
    """
    One figure of stacked bars, with one panel per name.

    shares: tables by name (see outcomes_by_position)
    names: which of those tables to draw, left to right
    leave_out: the outcomes not to draw (a list, can be empty)
    note: small text under the last panel, or None
    """
    panels = new_graph(panels=len(names), width=5 + 3 / len(names), height=5)
    if len(names) == 1:
        panels = [panels]

    for ax, name in zip(panels, names):
        is_first = name == names[0]
        is_last = name == names[-1]

        # Colours and stripes are picked from the full table, before anything
        # is left out, so each outcome looks the same whatever is drawn.
        every = shares[name]
        wrong = list(every.columns[1:4])
        kept = [column for column in every.columns if column not in leave_out]
        table = every[kept]

        title = None
        if len(names) > 1:
            title = name.capitalize() if "lists" in name else f"{name.capitalize()} lists"

        stacked_bars(table, ax=ax,
                     colors=[OUTCOME_COLORS[list(every.columns).index(column)] for column in kept],
                     striped=[column for column in wrong if column in kept],
                     legend=is_last,
                     title=title,
                     xlabel="position of the word in the list",
                     ylabel="share of shown words" if is_first else None,
                     xticks=table.index, ylim=(0, 1),
                     note=note if is_last else None,
                     save_as=save_as if is_last else None)


def outcomes_by_position(shares, leave_out=None, n_people=None,
                         save_as="number_errors/2_outcomes_by_position"):
    """
    What happened to every shown word, at each list position, as stacked bars.
    Two figures:
    <save_as>           all lists, one panel
    <save_as>_by_type   random lists and temporal lists, two panels

    shares: {"all lists": table, "random": ..., "temporal": ...}
    Each table has one row per list position and one column per outcome,
    in stacking order. Columns 2 to 4 are the wrong numbers (drawn striped).
    """
    note = None if n_people is None else f"Average of {n_people} people. Striped = the number was wrong."
    leave_out = [] if leave_out is None else leave_out

    by_type = [name for name in shares if name in TYPE_COLORS]
    the_rest = [name for name in shares if name not in TYPE_COLORS]

    _outcome_panels(shares, the_rest, leave_out, note, save_as)
    _outcome_panels(shares, by_type, leave_out, note, f"{save_as}_by_type")


def right_by_order(mean, error=None, within=0, n_people=None, save_as="auto"):
    """
    Share of spoken numbers that were right, at each place in the recall.
    Two panels: all lists; random against temporal lists.

    mean: table: one row per recall order, columns "all lists", "random", "temporal"
    """
    words, tag = _right(within)
    if save_as == "auto":
        save_as = f"number_errors/3_by_recall_order_{tag}"

    note = None
    if n_people is not None:
        first, last = n_people.index[0], n_people.index[-1]
        note = f"{n_people[first]} people at recall order {first}, {n_people[last]} at {last}."
        if error is not None:
            note += " Vertical bars = standard error across people."

    _all_and_by_type(mean, error,
                     title=f"Number {words}",
                     xlabel="recall order (1 = the first word recalled in the list)",
                     ylabel=f"share of spoken numbers {words}",
                     note=note,
                     save_as=save_as)


# --- The decision graphs ---

def _recalled(within):
    """The words for one way of counting a word as recalled."""
    if within is None:
        return "share of shown words recalled", "words"
    if within == 0:
        return "share of shown words recalled with the exact number", "exact"
    return f"share of shown words recalled, number off by {within} at most", f"within_{within}"


def _link(link, which):
    """One kind of list's row of the `link` table, as text."""
    row = link.loc[which]
    p = "< .001" if row.p < 0.001 else "= " + f"{row.p:.2f}".lstrip("0")
    return f"{row.rho:+.2f} (p {p}, {int(row.n)} people)"


def recall_vs_typed_error(recall, off_by, too_few=None, link=None, within=None,
                          save_as="auto"):
    """
    One dot per person: how much they recall, against how far off their
    typed average is. Two panels: all lists; random against temporal lists.
    In the second panel every person has two dots, one per list type,
    joined by a thin line.

    recall, off_by: tables: one row per person, columns "all lists", "random", "temporal"
    """
    xlabel, tag = _recalled(within)
    if save_as == "auto":
        save_as = f"decision_mem/1_recall_vs_typed_error_{tag}"

    ylabel = "how far off the typed average was, in tip points"
    has_hollow = too_few is not None and len(too_few) > 0
    top = float(off_by.max().max()) * 1.12

    left_note, right_note = None, None
    if link is not None:
        left_note = f"Rank correlation across the filled dots: {_link(link, 'all lists')}"
        right_note = ("A line joins one person's two dots.\n"
                      "Rank correlation across the filled dots (hollow = too few lists).\n"
                      f"Random: {_link(link, 'random')}. Temporal: {_link(link, 'temporal')}.")

    left, right = new_graph(panels=2, width=6.5)

    person_scatter(recall["all lists"], off_by["all lists"], hollow=too_few, ax=left,
                   color=WHITE,
                   filled_label="enough lists" if has_hollow else None,
                   hollow_label="too few lists" if has_hollow else None,
                   title="Recall against typed-average error: all lists",
                   xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, top),
                   note=left_note)

    for person in recall.index:
        right.plot(recall.loc[person, ["random", "temporal"]],
                   off_by.loc[person, ["random", "temporal"]],
                   color=DIM, linewidth=1, alpha=0.6, zorder=2)

    for list_type, color in TYPE_COLORS.items():
        person_scatter(recall[list_type], off_by[list_type], hollow=too_few, ax=right,
                       color=color, marker=TYPE_MARKERS[list_type],
                       filled_label=f"{list_type} lists",
                       title="Random against temporal lists",
                       xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, top),
                       note=right_note)

    if save_as is not None:
        save(right, save_as)


def regression(result, pull, save_as="decision_mem/2_regression"):
    """
    The regression from decision_mem. Two panels.
    Left:  the pull, one dot per list. The line has slope b_recalled.
    Right: how much the typed average follows the true average, and how much
    it follows the recalled words, for each kind of list.

    result: one row for each of "all lists", "random", "temporal", with b_true,
    b_recalled and the half widths of their 95% CIs (range_true, range_recalled)
    pull: one row per list, with recalled_minus_true and typed_adjusted
    """
    left, right = new_graph(panels=2, width=6.5, height=5.5)
    everyone = result.loc["all lists"]

    scatter(pull.recalled_minus_true, pull.typed_adjusted, ax=left, color=WHITE,
            title="The pull of the recalled words, one dot per list",
            xlabel="average tip of the recalled words minus the true average",
            ylabel="typed average, all else in the formula removed",
            note=f"{int(everyone.lists)} lists, {int(everyone.people)} people. "
                 f"Line: slope {everyone.b_recalled:.2f} (flat = no pull).")
    ends = np.array([pull.recalled_minus_true.min(), pull.recalled_minus_true.max()])
    left.plot(ends, everyone.b_recalled * ends, color=YELLOW, linewidth=2.5, zorder=4)

    looks = {"all lists": (-0.22, WHITE, "D"),
             "random": (0, TYPE_COLORS["random"], TYPE_MARKERS["random"]),
             "temporal": (0.22, TYPE_COLORS["temporal"], TYPE_MARKERS["temporal"])}

    for which, (shift, color, marker) in looks.items():
        row = result.loc[which]
        x = [0 + shift, 1 + shift]
        y = [row.b_true, row.b_recalled]

        curve(x, y, [row.range_true, row.range_recalled], ax=right,
              color=color, marker=marker, line="none",
              label=which if which == "all lists" else f"{which} lists",
              title="What the typed average follows",
              ylabel="change in typed average per 1 tip point",
              ylim=(-0.1, 1),
              note="Vertical bars = 95% confidence interval. A bar that crosses 0 = no clear effect.")
        for each_x, each_y in zip(x, y):
            right.annotate(f"{each_y:.2f}", (each_x, each_y), xytext=(8, 0),
                           textcoords="offset points", color=TEXT, fontsize=10, va="center")

    add_line(right, 0)
    right.set_xticks([0, 1], ["the true average\n(b_true)", "the recalled words\n(b_recalled)"])
    right.set_xlim(-0.5, 1.5)

    if save_as is not None:
        save(right, save_as)
