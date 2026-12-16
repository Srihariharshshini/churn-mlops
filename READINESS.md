# TelcoNova lab readiness review

| Check | Evidence | Open before a production rollout |
|---|---|---|
| Input validation and API authentication | API tests and Day 3 smoke checks | Production credentials and access review |
| Model lineage | Challenger DVC commit 4280418 and local registry promotion report | Verify the running release against the registry export |
| Drift monitoring | Grafana dashboard, firing ChurnRateShift, and three weekly reports | Validate live site alert delivery and response ownership |
| Release safety | Shadow replay and controlled canary rollback, plus router tests | Verify a live router rollout and rollback with shared state if using multiple replicas |
| Image and repository controls | Targeted Debian patch and green GitHub CI | Address residual scan findings and enforce branch protection on the private repository |

## Lab 4.4 governance cases

- Retention ranking. Use a shadow trial and a canary, tracking errors, latency, churn predictions and measured retention. The lab example is marketing analytics with human review.
- Phone instalment creditworthiness. The course classifies this as high risk. Test in shadow and review refusals with a human. Track errors and unfair disparities, retain decision records, and document oversight.
- CV ranking for interview selection. The course classifies this as high risk. Use shadow evaluation and a fairness review before exposure. Track group selection rates and use human oversight for decisions.

Course case descriptions: https://mtbinds.github.io/MLOPS-AIVANCITY/day-4/lab-4-4/
