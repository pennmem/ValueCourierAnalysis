import beh_helpers as bh
import classic_mem as mem
import draw, os


SCORED_FILE = "vcfrop_events_scored.csv"

if not os.path.exists(SCORED_FILE):
    events = bh.load_events()
    events = bh.add_recalled(events)
    events = bh.add_intrusion(events)
    bh.save_events(events, SCORED_FILE)
else:
    events = bh.load_events(SCORED_FILE)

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
