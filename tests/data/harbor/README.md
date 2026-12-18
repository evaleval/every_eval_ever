# Harbor fixtures

`terminal-bench-2.0/Terminus2__GLM-4.7/` is copied unmodified from the
[Terminal-Bench 2.0 leaderboard](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard)
(Apache-2.0), path `submissions/terminal-bench/2.0/Terminus2__GLM-4.7/`: the
submission's `metadata.yaml`, the job's `result.json` and `config.json`, and two of its
445 trials (`code-from-image__K28nyrs`, `prove-plus-comm__SijdpWV`) without their
recordings and logs.

`synthetic-job/` is written by hand in the layout Harbor 0.27 writes, to cover what the
leaderboard trials do not: two reward keys, a cancelled trial with no reward,
Terminus-2 context-summarization files beside the main trajectory (one referenced, one
not), an empty and a non-ATIF file in `agent/`, a harness log stored as
`agent/trajectory.json`, and ATIF with no steps.
