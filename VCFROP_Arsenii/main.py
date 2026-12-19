import beh_helpers as bh
import classic_mem as mem
import numbers_mem as num
import errors_mem as err
import decision_mem as dec
import draw, os

# file prep

SCORED_FILE = "vcfrop_events_scored.csv"

if not os.path.exists(SCORED_FILE):
    events = bh.load_events()
    events = bh.add_recalled(events)
    events = bh.add_intrusion(events)
    bh.save_events(events, SCORED_FILE)
else:
    events = bh.load_events(SCORED_FILE)

# words

chosen = mem.choose_lists(events, sessions=[1, 2, 3, 4, 5], ann_status=["human", "auto"])
words = mem.get_shown_words(chosen)              # one row per word shown
sequences = mem.get_said_sequences(chosen)       # what was said in each list, in order
people = mem.people_with_enough_lists(words, min_lists=10)

mem.print_recall_errors(chosen, people)

per_person, too_few, average = mem.recall_probability(words, people)
draw.recall_probability(per_person, too_few, average)

mean, error = mem.serial_position_curve(words, people)
draw.serial_position_curve(mean, error)

mean, error = mem.first_recall(sequences, people)
draw.first_recall(mean, error)

mean, error = mem.lag_crp(sequences, people)
draw.lag_crp(mean, error)

# words, random against temporal lists

list_types = mem.get_list_types(chosen)          # which list is random, which temporal

per_person, too_few, average = mem.recall_probability(words, people, by_type=True)
draw.recall_probability_by_type(per_person, too_few, average)

mean, error = mem.serial_position_curve(words, people, by_type=True)
draw.serial_position_curve_by_type(mean, error)

mean, error = mem.first_recall(sequences, people, list_types)
draw.first_recall_by_type(mean, error)

mean, error = mem.lag_crp(sequences, people, list_types)
draw.lag_crp_by_type(mean, error)

# numbers

spoken = num.get_spoken_numbers(chosen)          # one row per recalled word that got a number
typed = num.get_typed_averages(chosen)           # one row per list
num.print_counts(chosen, spoken, typed)          # how much data goes in

share, outside = num.error_histogram(spoken)
draw.error_histogram(share)

per_person, too_few, average = num.share_exact(spoken, people)
draw.share_exact(per_person, too_few, average)

true_average, typed_average = num.typed_vs_true(typed)
draw.typed_vs_true(true_average, typed_average)

per_person, too_few, average, benchmark = num.typed_error(typed, people)
draw.typed_error(per_person, too_few, average, benchmark)

# numbers, random against temporal lists

share, outside = num.error_histogram(spoken, by_type=True)
draw.error_histogram_by_type(share)

per_person, too_few, average = num.share_exact(spoken, people, by_type=True)
draw.share_exact_by_type(per_person, too_few, average)

draw.typed_vs_true_by_type(true_average, typed_average)

per_person, too_few, average, benchmark = num.typed_error(typed, people, by_type=True)
draw.typed_error_by_type(per_person, too_few, average, benchmark)

# number errors 

for within in [0, 3, 10]:
    mean, error = err.right_by_position(spoken, people, within)
    draw.right_by_position(mean, error, within, n_people=len(people))

    mean, error, n_people = err.right_by_order(spoken, people, within)
    draw.right_by_order(mean, error, within, n_people=n_people)

# the three versions of "right" on one graph, all lists

mean, error = err.for_each_within(err.right_by_position, spoken, people)
draw.right_by_position_together(mean, error)

mean, error = err.for_each_within(err.right_by_order, spoken, people)
draw.right_by_order_together(mean, error)

shares = err.outcomes_by_position(words, spoken, people)
draw.outcomes_by_position(shares, leave_out=["recalled, no number", "not recalled"])

# typed average, regression 

for within in [None, 0, 3, 10]:
    recall, off_by, too_few, link = dec.recall_vs_typed_error(words, spoken, typed, people, within)
    draw.recall_vs_typed_error(recall, off_by, too_few, link, within)

result, pull = dec.regression(words, typed)
dec.print_regression(result)
draw.regression(result, pull)
