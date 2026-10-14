# Evaluation

Experiments that produce the report's numbers live here, one folder each:
`faculty_maps/` (edge F1 and direction against faculty maps), `junyi/` (learner model
AUC gain, seeded remediation, simulated placement), `verifier/` (small model against
the 7B model). Each experiment reads a pipeline config, so comparing two plugs means
comparing two configs.

`gold/` holds the hand-labelled gold sets for the compiler. Label one with
`python eval/gold/label.py --run runs/<name>` (one segment at a time: concepts, their
roles, prerequisite pairs; saved to `eval/gold/<playlist>.json` after every segment),
then score any run of that playlist with `python eval/gold/score.py --run runs/<name>`
(precision, recall and F1 of mentions and roles).
