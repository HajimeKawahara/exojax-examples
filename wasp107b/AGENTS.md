Write project files in English. Communicate with the user in Japanese.

Use the local ExoJAX implementation, including its OrthRAMP functions, and
the CUDA device for atmospheric calculations. Stop and notify the user
before implementing a missing ExoJAX capability or starting a new data
reduction. Treat the old CPU calculations as exploration.

Keep everything under `~/wasp107b-reserved/` closed until the applicable
numerical prediction, controls, decision rules and scorer are preregistered
and verified in MCEG. This includes directory listings, hashes, alternate
reductions and the old object store. Never access a copy to bypass the split.
Register each independent visit separately. Log first access before reading
any protected bytes. Count an opened test only once, even after an error.

Use `work/split/train.npz` and the documented calibration products before
registration. See `mceg/reserve.md`, `mceg/visit_ledger.md` and the GPU plan.
Record new trials under `wasp107b.gpu` in `results/trial-store`. Keep the
historical study and its trial records intact.

For continuation, all five released visits have already been inspected.
Use the released products for exploratory work. Never count another
reduction of a visit as a fresh test. Use the project environment and
MCEG 0.3.2. Keep large outputs by reference with the 8 KiB capture
limit in unified/run.py. See MIGRATION.md for the private files.

Prefer ExoFamily. Check current ExoDepot methods for missing tools
and register reusable additions there with synthetic checks. Keep the
data, tickets and project results private.
