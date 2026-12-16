import beh_helpers as bh
import classic_mem as mem
import numbers_mem as num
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
draw.serial_position_curve(mean, error, n_people=len(people))

mean, error = mem.first_recall(sequences, people)
draw.first_recall(mean, error, n_people=len(people))

mean, error = mem.lag_crp(sequences, people)
draw.lag_crp(mean, error, n_people=len(people))

# numbers

spoken = num.get_spoken_numbers(chosen)          # one row per recalled word that got a number
typed = num.get_typed_averages(chosen)           # one row per list
num.print_counts(chosen, spoken, typed)          # how much data goes in

share, outside = num.error_histogram(spoken)
draw.error_histogram(share, outside, note=num.describe(spoken, "spoken numbers"))

per_person, too_few, average = num.share_exact(spoken, people)
draw.share_exact(per_person, too_few, average)

true_average, typed_average = num.typed_vs_true(typed)
draw.typed_vs_true(true_average, typed_average, note=num.describe(typed))

per_person, too_few, average, benchmark = num.typed_error(typed, people)
draw.typed_error(per_person, too_few, average, benchmark)

# numbers, random against temporal lists

share, outside = num.error_histogram(spoken, by_type=True)
draw.error_histogram_by_type(share, outside, note=num.describe(spoken, "spoken numbers", by_type=True))

per_person, too_few, average = num.share_exact(spoken, people, by_type=True)
draw.share_exact_by_type(per_person, too_few, average)

draw.typed_vs_true_by_type(true_average, typed_average, note=num.describe(typed, by_type=True))

per_person, too_few, average, benchmark = num.typed_error(typed, people, by_type=True)
draw.typed_error_by_type(per_person, too_few, average, benchmark)
