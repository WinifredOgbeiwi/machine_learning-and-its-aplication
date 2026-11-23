# Lab 06: Training pipelines and project proposal

## 1. Goal
Make the Lab 3 CNN YAML + MLflow driven, profile it, study workers/batch/schedulers, test grad accumulation and resume, and write a project proposal.

## 2. Method
- `config.yaml` holds seed, batch size, optimizer, scheduler, etc.
- `train.py` trains, checkpoints and logs to MLflow.
- `run_lab06.py` runs the studies and saves plots/metrics.
- Proposal: `project_proposal.md`.

## 3. Results
Run `python lab06/src/run_lab06.py` to fill `results/metrics.json`, `workers_plot.png` and `resume_curve.png`.

That run covers:
- one-epoch profile share (data / forward / backward / optimizer)
- num_workers 0,1,2,4,8
- batch sizes 32…512 (throughput, memory, acc)
- Adam/SGD × StepLR / Cosine / Plateau (10 epochs)
- batch 256 vs accum 64×4
- stop at epoch 3 and resume

## 4. Conclusions
1. One config makes experiments easy to repeat and log.
2. Profile first before adding workers.
3. Checkpoints + grad accumulation matter for real training.

See `project_proposal.md` for the individual project.
