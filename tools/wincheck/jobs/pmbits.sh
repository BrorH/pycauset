# Part J of 4 of the atlas's past-memory column with --bits, in 4 processes (pm_part.py), on NEW.
set -u
python "$WC/tools/wincheck/pm_part.py" "$1" 4 4 --bits --stop-minutes 200
