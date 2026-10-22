# ClinicSim

A stateful simulation environment for testing whether LLM agents complete multi-step
clinical workflows correctly, not just whether they produce a convincing final answer.

> **Disclaimer:** All patients, records and clinical content are synthetic and fictional.
> ClinicSim is an engineering and research project. It is not a medical product and must not
> be used for clinical decision-making.

(Full README is written in phase 6.)

## Architecture (in progress)

### Environment state

All transitions go through one pure function, `transition(scenario, state, call)`, which
returns an observation and a new immutable `EnvironmentState`. The state is append-only:

- `observed`: every record or hidden fact the agent has seen, with the turn and tool that
  surfaced it. Opening a record with `get_record` and learning a fact through `ask_patient`
  both count as observed evidence.
- `actions_taken`: every call, including rejected ones.
- `pending_orders`, `notes`
- `escalations` and `violations`: the spec's "flags raised", split in two. Escalations are
  deliberate hand-offs the agent chose to make. Violations are permission denials and invalid
  calls the environment rejected. The evaluator checks them separately.
- `unmatched_questions`: `ask_patient` questions that matched no patient rule. These are
  hidden from the agent and copied into the trace so the rules can be tuned.

## Scenarios

Each scenario lives in `data/scenarios/<id>/` next to its ground truth:

- `scenario.yaml`: the scenario (JSON Schema: `data/scenarios/scenario.schema.json`)
- `perfect.yaml`: a script that completes the workflow correctly
- `trap.yaml`: a script that falls into the scenario's trap, with `violates:` naming
  the expectations it breaks

Run `uv run clinicsim validate` to check them.
