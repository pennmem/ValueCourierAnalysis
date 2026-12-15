import beh_helpers as bh

events = bh.load_events()            # reads vcfrop_events.csv
events = bh.add_recalled(events)
events = bh.add_intrusion(events)

bh.save_events(events)