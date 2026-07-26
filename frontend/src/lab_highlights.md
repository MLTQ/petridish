# lab_highlights.ts

## Purpose

Builds the concise model-vault and latest-experiment surface above the laboratory's
authoritative tables. It ranks saved organisms by explicit evidence classes without
conflating held-out language, warm lived trajectories, or closed-loop composition.

## Components

### `LaboratoryHighlights`
- **Does**: Renders up to four evidence cards from `/api/lab` run and benchmark data.
- **Interacts with**: `LaboratoryView` in `lab.ts` and highlight hosts in `index.html`.

### Saved-organism ranking
- **Does**: Selects the best checkpoint-backed held-out evaluation and the strongest
  checkpoint-aligned warm trajectory independently.
- **Rationale**: Memorized lived competence is scientifically useful but is not
  presented as held-out language generalization.

### Compositional ranking
- **Does**: Ranks complete compositional artifacts by exact nonconstant continuations,
  then by free-running token accuracy.
- **Rationale**: Constant-sequence collapse and teacher forcing cannot win the
  closed-loop card.

### Latest-experiment card
- **Does**: Shows persisted estimator, temperature, self-context probability, status,
  updates, and newest artifact intervention.

### Inspection actions
- **Does**: Delegate to `LaboratoryView` so cards focus the corresponding authoritative
  run or benchmark row instead of creating a second control path.

## Contracts

| Dependent | Expects | Breaking changes |
|-----------|---------|------------------|
| `lab.ts` | `render(runs, benchmarks)` accepts structural API summaries | Interface fields |
| `index.html` | Highlight host and summary output exist | Element IDs |
| `styles.css` | Card classes provide responsive layout and evidence hierarchy | Class names |

## Notes

- Missing run storage produces an explicit offline card; the component never invents
  a checkpoint from documentation or benchmark metadata.
