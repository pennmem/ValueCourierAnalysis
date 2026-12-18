# Everything related to utils of VCFROP experiment

Here we've got utils, experiment descriptions and data structures of imports

- .vscode is automatically created to store workspace-specific config on env preferencess, editor settings, formatting

# Goliath pull process

- Once you airdropped the file from goliath, write "bash ~/bin/vcfrop_import.sh ~/Downloads/vcfrop_export_<date>.tgz"
- Put cml folder into VCFROP folder replacing current one
- wordpool (373 words repeated across all experiments), all_items, all_stores, language are identical across all folders
- Inside session folder:
    - session.jsonl is game's full log, mostly movement
    - per one trial is .lst file, it's the original 15 word list in order shown (it's a subset of game's log)
    - per one trial is .ann files, created by annotator detailing what participant said
    - config.json and VCBehOnly.json are this session's configs