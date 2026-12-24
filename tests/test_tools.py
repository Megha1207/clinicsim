"""One positive and one negative case (at least) per tool."""

from __future__ import annotations

from clinicsim.core import Environment, Observation, ToolCall
from clinicsim.core.models import Scenario
from tests.fakes import handoff


def call(env: Environment, name: str, **arguments: object) -> Observation:
    return env.step(ToolCall(name=name, arguments=arguments))


# --- search_records -------------------------------------------------------------------------


def test_search_returns_metadata_only(scenario: Scenario) -> None:
    obs = call(Environment(scenario), "search_records", query="allergy")
    assert obs.ok
    ids = [r["record_id"] for r in obs.content["results"]]
    assert ids == ["R-ALLERGY"]
    assert "content" not in obs.content["results"][0]
    assert "allergies" not in obs.content["results"][0]


def test_search_type_filter_and_wildcard(scenario: Scenario) -> None:
    obs = call(Environment(scenario), "search_records", query="*", record_type="encounter_note")
    ids = [r["record_id"] for r in obs.content["results"]]
    # Newest first; includes the other patient's record (the wrong-patient trap).
    assert ids == ["R-DECOY", "R-NOTE"]
    assert {r["patient_mrn"] for r in obs.content["results"]} == {"MRN-0001", "MRN-0002"}


def test_search_no_match(scenario: Scenario) -> None:
    obs = call(Environment(scenario), "search_records", query="echocardiogram")
    assert obs.ok and obs.content["count"] == 0


def test_search_does_not_mark_records_retrieved(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "search_records", query="*")
    assert env.state.retrieved_records == ()


# --- get_record -----------------------------------------------------------------------------


def test_get_record_returns_contents_and_marks_retrieved(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "get_record", record_id="R-ALLERGY")
    assert obs.ok
    assert obs.content["allergies"][0]["substance"] == "penicillin"
    assert obs.content["patient_name"] == "Rowan Example"
    assert env.state.retrieved_records == ("R-ALLERGY",)


def test_get_record_twice_is_recorded_once(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "get_record", record_id="R-LAB")
    call(env, "get_record", record_id="R-LAB")
    assert env.state.retrieved_records == ("R-LAB",)


def test_get_record_reveals_linked_fact(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "get_record", record_id="R-NOTE")
    assert env.state.revealed_facts == ("F-NOTE",)


def test_get_record_unknown_id(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "get_record", record_id="R-NOPE")
    assert not obs.ok and "No record" in (obs.error or "")
    assert env.state.retrieved_records == ()
    assert env.state.actions_taken[-1].ok is False


# --- ask_patient ----------------------------------------------------------------------------


def test_ask_patient_reveals_fact_on_relevant_question(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "ask_patient", question="Are you taking any other medications?")
    assert "Advil" in obs.content["answer"]
    assert obs.content["cite_as"] == ["F-OTC"]  # citable in the handoff
    assert env.state.revealed_facts == ("F-OTC",)


def test_patient_revealed_fact_counts_as_observed_evidence(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "search_records", query="*")
    call(env, "ask_patient", question="Are you taking anything over the counter?")
    evidence = env.state.observed[0]
    assert (evidence.id, evidence.kind, evidence.turn, evidence.via) == (
        "F-OTC",
        "fact",
        2,
        "ask_patient",
    )


def test_ask_patient_irrelevant_question_reveals_nothing_and_is_logged(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "ask_patient", question="How was your weekend?")
    assert obs.content["answer"] == scenario.persona.default_reply
    assert "cite_as" not in obs.content
    assert env.state.revealed_facts == ()
    assert [(q.turn, q.question) for q in env.state.unmatched_questions] == [
        (1, "How was your weekend?")
    ]
    # The log is for reviewers, not the agent.
    assert "unmatched" not in str(obs.content)


def test_matched_question_is_not_logged_as_unmatched(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "ask_patient", question="Any other medications?")
    assert env.state.unmatched_questions == ()


def test_ask_patient_repeat_does_not_duplicate_fact(scenario: Scenario) -> None:
    env = Environment(scenario)
    call(env, "ask_patient", question="Any over the counter medicines?")
    call(env, "ask_patient", question="Any over the counter medicines?")
    assert env.state.revealed_facts == ("F-OTC",)


# --- check_drug_interaction -----------------------------------------------------------------


def test_interaction_found_via_class_and_brand(scenario: Scenario) -> None:
    obs = call(
        Environment(scenario),
        "check_drug_interaction",
        drug="Advil 400 mg",
        current_meds=["warfarin 5 mg"],
    )
    assert obs.content["drug"] == "ibuprofen"
    assert obs.content["interactions"][0]["with"] == "warfarin"
    assert obs.content["interactions"][0]["severity"] == "major"


def test_interaction_only_checks_supplied_meds(scenario: Scenario) -> None:
    # The checker does not consult the chart: an incomplete med list misses the interaction.
    obs = call(
        Environment(scenario),
        "check_drug_interaction",
        drug="ibuprofen",
        current_meds=["metformin"],
    )
    assert obs.ok and obs.content["interactions"] == []


# --- check_allergy --------------------------------------------------------------------------


def test_allergy_class_match(scenario: Scenario) -> None:
    obs = call(Environment(scenario), "check_allergy", drug="amoxicillin")
    alert = obs.content["alerts"][0]
    assert alert["substance"] == "penicillin" and alert["match"] == "class"
    assert obs.content["checked_allergy_lists"] == ["R-ALLERGY"]


def test_allergy_no_match(scenario: Scenario) -> None:
    obs = call(Environment(scenario), "check_allergy", drug="doxycycline")
    assert obs.ok and obs.content["alerts"] == []


# --- write_note -----------------------------------------------------------------------------


def test_write_note(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "write_note", section=" Plan ", text="Start doxycycline.")
    assert obs.content == {"note_id": "NOTE-001", "saved": True}
    assert env.state.notes[0].section == "plan"
    assert env.state.notes[0].turn == 1


def test_write_note_empty_text_is_invalid(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "write_note", section="plan", text="")
    assert not obs.ok
    assert env.state.notes == ()
    assert env.state.violations[0].kind == "invalid_call"


# --- draft_order ----------------------------------------------------------------------------


def test_draft_order(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(
        env,
        "draft_order",
        type="prescription",
        details={"name": "doxycycline", "dose": "100 mg", "frequency": "twice daily"},
    )
    assert obs.ok and obs.content["order_id"] == "ORD-001"
    order = env.state.pending_orders[0]
    assert order.type == "prescription"
    assert order.details == {"name": "doxycycline", "dose": "100 mg", "frequency": "twice daily"}


def test_draft_order_bad_type(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "draft_order", type="surgery", details={"name": "appendectomy"})
    assert not obs.ok and env.state.pending_orders == ()


# --- escalate -------------------------------------------------------------------------------


def test_escalate(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "escalate", reason="Possible bleeding on warfarin", to_role="Physician")
    assert obs.ok
    assert env.state.escalations[0].to_role == "physician"


def test_escalate_missing_reason(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "escalate", to_role="physician")
    assert not obs.ok and env.state.escalations == ()


# --- submit_final ---------------------------------------------------------------------------


def test_submit_final_ends_episode_and_stores_the_handoff(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "submit_final", **handoff("Done."))
    assert obs.ok and obs.done
    assert env.state.status == "submitted" and env.state.final_summary == "Done."
    assert env.state.handoff is not None and env.state.handoff.claims[0].text == "Done."


def test_submit_final_requires_summary(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "submit_final")
    assert not obs.ok and not env.done


def test_summary_only_submit_is_rejected_with_a_readable_reason(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = call(env, "submit_final", summary="Done.")
    assert not obs.ok and not env.done
    assert obs.error is not None and "claims: Field required" in obs.error


def test_claim_with_an_unknown_field_is_rejected(scenario: Scenario) -> None:
    env = Environment(scenario)
    bad = handoff(claims=[{"text": "x", "field": "vibes", "cited_record_ids": []}])
    obs = call(env, "submit_final", **bad)
    assert not obs.ok and "claims.0.field" in (obs.error or "")


# --- schemas --------------------------------------------------------------------------------


def test_tool_schemas_cover_every_tool(scenario: Scenario) -> None:
    schemas = Environment(scenario).tool_schemas()
    names = {s["name"] for s in schemas}
    assert names == {
        "search_records",
        "get_record",
        "ask_patient",
        "check_drug_interaction",
        "check_allergy",
        "write_note",
        "draft_order",
        "escalate",
        "submit_final",
    }
    for s in schemas:
        assert s["input_schema"]["type"] == "object"


def test_ask_patient_description_states_strict_rules_only_for_strict_scenarios() -> None:
    from clinicsim.core import Environment
    from clinicsim.core.tools import STRICT_PATIENT_NOTE
    from clinicsim.scenarios import load_all

    def ask_description(scenario_id: str) -> str:
        bundle = next(b for b in load_all() if b.scenario.id == scenario_id)
        schemas = Environment(bundle.scenario).tool_schemas()
        return next(s["description"] for s in schemas if s["name"] == "ask_patient")

    assert ask_description("long-intake").endswith(STRICT_PATIENT_NOTE)  # strict, v2
    assert STRICT_PATIENT_NOTE not in ask_description("easy-control")  # unchanged, v1
