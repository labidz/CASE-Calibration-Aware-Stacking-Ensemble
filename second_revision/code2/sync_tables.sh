#!/bin/bash
# copy generated tables and figures into the manuscript folder
for f in /home/claude/work/out2/tables/*.tex; do cp "$f" /home/claude/work/paper2/src/tab_$(basename "$f"); done
for f in /home/claude/work/out2/figs/*.pdf; do cp "$f" /home/claude/work/paper2/src/; done
ls /home/claude/work/paper2/src | grep -E "^tab_|fig_protocol|fig_lcurve"
