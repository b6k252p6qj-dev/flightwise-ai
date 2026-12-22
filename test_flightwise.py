"""Automated unit and integration tests for FlightWise AI.

Uses unittest and the project's real DRCT response snapshot (drct_debug.json)
plus mocked network failure modes so tests run reliably offline and never expose secrets.
"""

from __future__ import annotations

import io
import json
import socket
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import flight_agent as core
from travel_assistant import (
    FlightWiseAssistant,
    TravelState,
    tool_compare_and_rank_flights,
)

PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DRCT_FILE = PROJECT_DIR / "drct_debug.json"


def load_sample_drct_payload():
    return json.loads(SAMPLE_DRCT_FILE.read_text(encoding="utf-8"))


class TestAirportLookup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = core.load_airports()

    def test_english_city_lookup(self):
        bgw = core.find_airports("Baghdad", self.airports)
        zrh = core.find_airports("Zurich", self.airports)
        self.assertTrue(bgw and bgw[0]["code"] == "BGW")
        self.assertTrue(zrh and zrh[0]["code"] == "ZRH")

    def test_arabic_city_aliases(self):
        bgw = core.find_airports("بغداد", self.airports)
        zrh = core.find_airports("زيورخ", self.airports)
        ist = core.find_airports("إسطنبول", self.airports)
        self.assertEqual(bgw[0]["code"], "BGW")
        self.assertEqual(zrh[0]["code"], "ZRH")
        self.assertEqual(ist[0]["code"], "IST")

    def test_iata_code_lookup(self):
        self.assertEqual(core.find_airports("BGW", self.airports)[0]["code"], "BGW")
        self.assertEqual(core.find_airports("zrh", self.airports)[0]["code"], "ZRH")

    def test_major_airport_prioritized_for_london(self):
        london = core.find_airports("London", self.airports)
        self.assertTrue(len(london) >= 2)
        self.assertEqual(london[0]["code"], "LHR")
        amman = core.find_airports("Amman", self.airports)
        self.assertEqual(amman[0]["code"], "AMM")
        zurich_umlaut = core.find_airports("Zürich", self.airports)
        self.assertEqual(zurich_umlaut[0]["code"], "ZRH")

    def test_unknown_city_returns_empty(self):
        self.assertEqual(core.find_airports("AtlantisNotACity", self.airports), [])


class TestOfferParsingAndRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_sample_drct_payload()
        cls.offers, cls.rejected = core.parse_flight_offers(cls.raw)

    def test_parses_real_drct_snapshot_with_baggage_and_fares(self):
        self.assertGreater(len(self.offers), 0)
        first = self.offers[0]
        self.assertEqual(first["origin"], "BGW")
        self.assertEqual(first["destination"], "ZRH")
        self.assertEqual(first["currency"], "EUR")
        self.assertGreater(first["duration_seconds"], 0)
        self.assertTrue(first["baggage"], "Expected baggage items resolved via fare_map")
        self.assertTrue(first["checked_bag_included"])
        self.assertTrue(first["carry_on_included"])
        self.assertEqual(first["fare_name"], "Eco Fly")
        self.assertIsNotNone(first["base_fare"])
        self.assertIsNotNone(first["taxes"])

    def test_ranking_cheapest_vs_fastest(self):
        cheapest_res = tool_compare_and_rank_flights(
            self.offers, priority="cheapest", budget=1500, budget_currency="EUR"
        )
        fastest_res = tool_compare_and_rank_flights(
            self.offers, priority="fastest", budget=1500, budget_currency="EUR"
        )
        top_cheap = cheapest_res["ranked_offers"][0]
        top_fast = fastest_res["ranked_offers"][0]

        self.assertEqual(top_cheap["price"], min(o["price"] for o in self.offers))
        self.assertEqual(top_fast["duration_seconds"], min(o["duration_seconds"] for o in self.offers))
        self.assertLess(top_fast["duration_seconds"], top_cheap["duration_seconds"])
        self.assertIn("Lowest Price", top_cheap["badges"])
        self.assertIn("Fastest Journey", top_fast["badges"])
        self.assertTrue(top_cheap["within_budget"])

    def test_invalid_connection_rejected(self):
        bad_payload = {
            "segments": [
                {
                    "id": "s1",
                    "departure_date": "2027-01-15",
                    "departure_time": "14:00",
                    "arrival_date": "2027-01-15",
                    "arrival_time": "16:00",
                    "departure_airport": {"code": "BGW", "name": "Baghdad"},
                    "arrival_airport": {"code": "IST", "name": "Istanbul"},
                    "carrier": {"airline_name": "TestAir", "airline_code": "TA"},
                },
                {
                    "id": "s2",
                    "departure_date": "2027-01-15",
                    "departure_time": "12:00",  # departs before s1 arrives!
                    "arrival_date": "2027-01-15",
                    "arrival_time": "15:00",
                    "departure_airport": {"code": "IST", "name": "Istanbul"},
                    "arrival_airport": {"code": "ZRH", "name": "Zurich"},
                    "carrier": {"airline_name": "TestAir", "airline_code": "TA"},
                },
            ],
            "fares": [],
            "flights_options": [
                {
                    "flights": [{"segments": ["s1", "s2"]}],
                    "offers": [{"id": "bad1", "price": {"amount": 300, "currency": "EUR"}}],
                }
            ],
        }
        offers, rejected = core.parse_flight_offers(bad_payload)
        self.assertEqual(offers, [])
        self.assertEqual(rejected, 1)


class TestTravelAssistantWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = core.load_airports()
        cls.sample_payload = load_sample_drct_payload()

    def _make_assistant(self, search_side_effect=None):
        calls = []

        def fake_search(origin, dest, dep_date):
            calls.append((origin, dest, dep_date))
            if search_side_effect:
                return search_side_effect(origin, dest, dep_date)
            return self.sample_payload

        assistant = FlightWiseAssistant(
            airports_db=self.airports,
            search_fn=fake_search,
            use_llm=False,
        )
        return assistant, calls

    def test_natural_language_search_and_followups_without_redundant_api_call(self):
        assistant, calls = self._make_assistant()
        state = TravelState()

        # 1. Initial NL request
        reply1 = assistant.handle_message(
            "Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500",
            state,
        )
        self.assertTrue(reply1.did_search)
        self.assertEqual(reply1.mode_used, "fallback")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], ("BGW", "ZRH", "2027-01-15"))
        self.assertEqual(state.budget, 1500.0)
        self.assertEqual(state.budget_currency, "EUR")
        self.assertEqual(state.priority, "cheapest")
        self.assertGreater(len(state.ranked_offers), 0)
        tool_names = [t.tool for t in reply1.tool_trace]
        self.assertIn("lookup_airports", tool_names)
        self.assertIn("search_flights", tool_names)
        self.assertIn("rank_and_compare_flights", tool_names)

        # 2. Follow-up question about baggage (must NOT re-call API)
        reply2 = assistant.handle_message("Which flights include checked baggage?", state)
        self.assertFalse(reply2.did_search)
        self.assertEqual(len(calls), 1)
        self.assertIn("25 kg", reply2.message)
        self.assertEqual(reply2.tool_trace[0].tool, "inspect_current_offers")

        # 3. Re-rank request (must NOT re-call API)
        reply3 = assistant.handle_message("Show me the fastest option instead", state)
        self.assertFalse(reply3.did_search)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.priority, "fastest")
        self.assertEqual(state.ranked_offers[0]["duration_seconds"], 29400)

        # 4. Date change (MUST re-call API with new date)
        reply4 = assistant.handle_message("Now check 2027-01-20 instead", state)
        self.assertTrue(reply4.did_search)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], ("BGW", "ZRH", "2027-01-20"))

    def test_native_tool_calling_agent_loop_executes_real_tools(self):
        """Verify multi-step native tool-calling loop executes tools and feeds results back to LLM."""
        search_calls = []

        def fake_search(o, d, dt):
            search_calls.append((o, d, dt))
            return self.sample_payload

        # Simulate an LLM making 3 tool-calling turns then producing a grounded answer
        scripted_responses = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "lookup_airports", "arguments": {"query": "Baghdad"}}},
                    {"function": {"name": "lookup_airports", "arguments": {"query": "Zurich"}}},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_flights",
                            "arguments": {
                                "origin_code": "BGW",
                                "destination_code": "ZRH",
                                "departure_date": "2027-01-15",
                            },
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "rank_and_compare_flights",
                            "arguments": {
                                "priority": "fastest",
                                "max_budget": 1500,
                                "budget_currency": "EUR",
                            },
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "The fastest flight from BGW to ZRH on 2027-01-15 is Turkish Airlines at €601.44 (8h 10m).",
            },
        ]
        captured_messages = []

        def fake_chat(messages, tools=None, model=None, timeout=45, think=False):
            captured_messages.append(list(messages))
            return scripted_responses.pop(0)

        assistant = FlightWiseAssistant(
            airports_db=self.airports,
            search_fn=fake_search,
            chat_fn=fake_chat,
            use_llm=True,
            ollama_status={"available": True, "reachable": True, "model": "gemma4:e2b", "models": ["gemma4:e2b"]},
        )
        state = TravelState()
        reply = assistant.handle_message("Find the fastest flight from Baghdad to Zurich on 2027-01-15 under €1,500", state)

        self.assertEqual(reply.mode_used, "llm")
        self.assertIn("gemma4:e2b", reply.mode_label)
        self.assertTrue(reply.did_search)
        self.assertEqual(search_calls, [("BGW", "ZRH", "2027-01-15")])
        self.assertEqual(state.priority, "fastest")
        self.assertEqual(state.ranked_offers[0]["duration_seconds"], 29400)
        self.assertEqual(
            [t.tool for t in reply.tool_trace],
            ["lookup_airports", "lookup_airports", "search_flights", "rank_and_compare_flights"],
        )
        # Verify real tool outputs were fed back to the LLM as role='tool' messages
        tool_msgs = [m for m in captured_messages[-1] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 4)
        self.assertIn("BGW", tool_msgs[0]["content"])
        self.assertIn("ZRH", tool_msgs[1]["content"])

    def test_recommended_flight_baggage_followup_and_memory_retention(self):
        """Regression test: follow-up questions must retain route/date/budget/offers and never re-ask date."""
        assistant, calls = self._make_assistant()
        state = TravelState()

        # Initial search: Baghdad to Zurich on 2027-01-15 under €1,500
        r1 = assistant.handle_message(
            "Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500",
            state,
        )
        self.assertTrue(r1.did_search)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.origin_code, "BGW")
        self.assertEqual(state.destination_code, "ZRH")
        self.assertEqual(state.departure_date, "2027-01-15")
        self.assertEqual(state.budget, 1500.0)

        # Follow-up 1: direct question about recommended flight's checked baggage
        r2 = assistant.handle_message("Does the recommended flight include checked baggage?", state)
        self.assertFalse(r2.did_search)
        self.assertFalse(r2.needs_clarification)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.departure_date, "2027-01-15")
        self.assertEqual(state.destination_code, "ZRH")
        self.assertIn("yes", r2.message.lower())
        self.assertIn("option #1", r2.message.lower())
        self.assertIn("25 kg", r2.message.lower())
        self.assertNotIn("please share your", r2.message.lower())

        # Follow-up 2: re-mentioning Baghdad to Zurich (Zurich vs Zürich umlaut) must NOT reset route or re-search
        r3 = assistant.handle_message(
            "Does the recommended flight from Baghdad to Zurich include checked baggage?",
            state,
        )
        self.assertFalse(r3.did_search)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.destination_code, "ZRH")
        self.assertEqual(state.departure_date, "2027-01-15")
        self.assertIn("25 kg", r3.message.lower())

        # Follow-up 3: "Can I switch to the fastest flight?" must NOT parse "the" as a destination city
        r4 = assistant.handle_message("Can I switch to the fastest flight?", state)
        self.assertFalse(r4.did_search)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state.destination_code, "ZRH")
        self.assertEqual(state.priority, "fastest")
        self.assertEqual(state.ranked_offers[0]["duration_seconds"], 29400)

        # Follow-up 4: general follow-up without hardcoded keyword must still keep context and not ask for date
        r5 = assistant.handle_message("Tell me more about it", state)
        self.assertFalse(r5.did_search)
        self.assertFalse(r5.needs_clarification)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("departure date", r5.message.lower())

        # Follow-up 5: asking "Is it direct or does it have stops?" must NOT silently set max_stops=0
        r6 = assistant.handle_message("Is it direct or does it have stops?", state)
        self.assertFalse(r6.did_search)
        self.assertIsNone(state.max_stops)
        self.assertEqual(len(state.ranked_offers), 12)

        # Follow-up 6: schedule question must return exact departure & arrival times
        r7 = assistant.handle_message("What time does it depart and arrive?", state)
        self.assertFalse(r7.did_search)
        self.assertIn("departure", r7.message.lower())
        self.assertIn("arrival", r7.message.lower())

        # Follow-up 7: "Why did you recommend Option 1?" must explain Option #1 specifically
        r8 = assistant.handle_message("Why did you recommend Option 1?", state)
        self.assertFalse(r8.did_search)
        self.assertIn("why option #1", r8.message.lower())

        # Follow-up 8: changing origin ("Fly from Istanbul instead") must re-search IST -> ZRH keeping date & budget
        r9 = assistant.handle_message("Fly from Istanbul instead", state)
        self.assertTrue(r9.did_search)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], ("IST", "ZRH", "2027-01-15"))
        self.assertEqual(state.budget, 1500.0)

    def test_baggage_followup_honest_when_api_omits_baggage(self):
        """Regression test: when API omits baggage data, report unavailable and never fabricate."""
        no_baggage_payload = {
            "segments": [
                {
                    "id": "s1",
                    "departure_date": "2027-01-15",
                    "departure_time": "09:00",
                    "arrival_date": "2027-01-15",
                    "arrival_time": "14:00",
                    "flight_number": "101",
                    "departure_airport": {"code": "BGW", "name": "Baghdad International Airport"},
                    "arrival_airport": {"code": "ZRH", "name": "Zurich Airport"},
                    "carrier": {"airline_code": "XX", "airline_name": "Sample Air"},
                    "duration": 18000,
                }
            ],
            "fares": [{"id": "f1", "price_class_name": "Basic", "cabin_class": "Economy"}],
            "flights_options": [
                {
                    "flights": [{"journey_time": 18000, "segments": ["s1"]}],
                    "offers": [
                        {
                            "id": "off1",
                            "fares": [{"id": "f1", "segments": ["s1"]}],
                            "price": {"amount": 420.0, "currency": "EUR"},
                        }
                    ],
                }
            ],
        }
        assistant, calls = self._make_assistant(search_side_effect=lambda o, d, dt: no_baggage_payload)
        state = TravelState()

        assistant.handle_message("Baghdad to Zurich on 2027-01-15 under €1,000", state)
        self.assertEqual(len(calls), 1)

        reply = assistant.handle_message("Does the recommended flight include checked baggage?", state)
        self.assertFalse(reply.did_search)
        self.assertEqual(len(calls), 1)
        self.assertIn("not available", reply.message.lower())
        self.assertNotIn("25 kg", reply.message.lower())
        self.assertNotIn("yes", reply.message.lower())

    def test_llm_runtime_failure_falls_back_honestly(self):
        """When a configured LLM raises an error, fall back honestly and record last_llm_error."""
        def failing_chat(**kwargs):
            raise RuntimeError("simulated upstream 429")

        assistant = FlightWiseAssistant(
            airports_db=self.airports,
            search_fn=lambda o, d, dt: self.sample_payload,
            chat_fn=failing_chat,
            use_llm=True,
            engine_status={
                "available": True,
                "provider": "gemini",
                "provider_label": "Google Gemini (Cloud)",
                "model": "gemini-2.5-flash",
                "base_url": core.GEMINI_OPENAI_CHAT_URL,
                "reason": "",
            },
        )
        state = TravelState()
        reply = assistant.handle_message("Baghdad to Zurich on 2027-01-15 under €1,500", state)
        self.assertEqual(reply.mode_used, "fallback")
        self.assertEqual(reply.mode_label, "Rule-Based Fallback")
        self.assertIsNotNone(state.last_llm_error)
        self.assertIn("gemini", state.last_llm_error.lower())
        self.assertEqual(len(state.ranked_offers), 12)

    def test_clarification_flow_preserves_state(self):
        assistant, calls = self._make_assistant()
        state = TravelState()

        # Missing departure date
        reply1 = assistant.handle_message(
            "Find me an affordable flight from Baghdad to Zurich under €1,500",
            state,
        )
        self.assertTrue(reply1.needs_clarification)
        self.assertEqual(len(calls), 0)
        self.assertEqual(state.origin_query.lower(), "baghdad")
        self.assertEqual(state.destination_query.lower(), "zurich")
        self.assertEqual(state.budget, 1500.0)
        self.assertIn("departure date", reply1.message.lower())

        # User supplies date in follow-up turn
        reply2 = assistant.handle_message("January 15, 2027", state)
        self.assertFalse(reply2.needs_clarification)
        self.assertTrue(reply2.did_search)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], ("BGW", "ZRH", "2027-01-15"))

    def test_dns_error_and_timeout_handled_gracefully(self):
        def raise_dns(o, d, dt):
            raise core.NetworkResolutionError(
                "Could not resolve sandbox-api.drct.aero",
                details="[Errno 8] nodename nor servname provided, or not known",
            )

        assistant, _ = self._make_assistant(search_side_effect=raise_dns)
        state = TravelState()
        reply = assistant.handle_message("Baghdad to Zurich on 2027-01-15", state)
        self.assertIsNotNone(reply.error)
        self.assertEqual(reply.error["category"], "dns_error")
        self.assertEqual(state.last_error["category"], "dns_error")
        self.assertIn("sandbox-api.drct.aero", reply.message)

    def test_empty_api_results_handled_gracefully(self):
        assistant, _ = self._make_assistant(search_side_effect=lambda o, d, dt: {"flights_options": []})
        state = TravelState()
        reply = assistant.handle_message("Baghdad to Zurich on 2027-01-15", state)
        self.assertIsNone(reply.error)
        self.assertEqual(state.offers, [])
        self.assertIn("No flight offers", reply.message)


class TestSearchFlightsErrorClassification(unittest.TestCase):
    def test_urlerror_gaierror_classified_as_network_resolution_error(self):
        gai = socket.gaierror(8, "nodename nor servname provided, or not known")
        with mock.patch.dict("os.environ", {"DRCT_API_KEY": "test_dummy_key"}):
            with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError(gai)):
                with self.assertRaises(core.NetworkResolutionError) as ctx:
                    core.search_flights("BGW", "ZRH", "2027-01-15")
        self.assertEqual(ctx.exception.category, "dns_error")
        self.assertIn("sandbox-api.drct.aero", str(ctx.exception))

    def test_timeout_classified_as_api_connection_error(self):
        with mock.patch.dict("os.environ", {"DRCT_API_KEY": "test_dummy_key"}):
            with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
                with self.assertRaises(core.APIConnectionError) as ctx:
                    core.search_flights("BGW", "ZRH", "2027-01-15")
        self.assertEqual(ctx.exception.category, "timeout")

    def test_detect_llm_engine_cloud_modes(self):
        offline_ollama = {"available": False, "reachable": False, "provider": "none", "model": None, "models": [], "reason": "offline"}
        with mock.patch("flight_agent.load_local_env", return_value=False), \
             mock.patch("flight_agent.check_ollama_status", return_value=offline_ollama):
            # No keys -> honest fallback
            with mock.patch.dict("os.environ", {}, clear=True):
                eng = core.detect_llm_engine()
                self.assertFalse(eng["available"])
                self.assertEqual(eng["provider"], "fallback")
            # Optional free Gemini key -> Gemini cloud agent
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "dummy_test_key"}, clear=True):
                eng = core.detect_llm_engine()
                self.assertTrue(eng["available"])
                self.assertEqual(eng["provider"], "gemini")
            # GOOGLE_API_KEY alias also detected as Gemini cloud agent
            with mock.patch.dict("os.environ", {"GOOGLE_API_KEY": "dummy_test_key"}, clear=True):
                eng = core.detect_llm_engine()
                self.assertTrue(eng["available"])
                self.assertEqual(eng["provider"], "gemini")
            # Optional free Groq key -> Groq cloud agent
            with mock.patch.dict("os.environ", {"GROQ_API_KEY": "dummy_test_key"}, clear=True):
                eng = core.detect_llm_engine()
                self.assertTrue(eng["available"])
                self.assertEqual(eng["provider"], "groq")


class TestStreamlitAppRendering(unittest.TestCase):
    def test_streamlit_chat_search_followup_and_error_state(self):
        from streamlit.testing.v1 import AppTest

        sample = load_sample_drct_payload()
        cloud_fallback = {
            "available": False,
            "provider": "fallback",
            "provider_label": "Rule-Based Fallback",
            "model": None,
            "base_url": None,
            "reason": "cloud mode without LLM key",
        }

        with mock.patch("flight_agent.search_flights", return_value=sample), \
             mock.patch("flight_agent.detect_llm_engine", return_value=cloud_fallback):
            at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=15)
            at.run()
            self.assertFalse(at.exception, f"Initial render raised: {at.exception}")

            at.chat_input[0].set_value(
                "Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500"
            ).run()
            self.assertFalse(at.exception, f"Search render raised: {at.exception}")
            self.assertEqual(len(at.session_state["travel_state"].ranked_offers), 12)
            self.assertGreaterEqual(len(at.dataframe), 1)

            at.chat_input[0].set_value("Does the recommended flight include checked baggage?").run()
            self.assertFalse(at.exception, f"Follow-up render raised: {at.exception}")
            last_reply = at.session_state["messages"][-1]["content"]
            self.assertIn("25 kg", last_reply)
            self.assertNotIn("please share your", last_reply.lower())

            # Regression test: ensure rendered chat bubble HTML never contains blank lines before </div>
            import re
            for md in at.markdown:
                val = str(md.value)
                if "fw-msg is-user" in val:
                    self.assertNotIn("\n\n", val, "Blank line inside user message HTML causes literal </div> in CommonMark")
                    self.assertIsNone(
                        re.search(r"^\s+</div>", val, flags=re.M),
                        "Indented </div> inside user message HTML causes literal </div> rendering",
                    )
                    self.assertEqual(val.count("<div"), val.count("</div>"))

        # Verify clean_html_block & build_chat_message_html directly for literal </div> & XSS safety
        import streamlit_app as app_mod
        user_html = app_mod.build_chat_message_html({
            "role": "user",
            "content": "Does the recommended flight include checked baggage?\nThanks!",
        })
        self.assertNotIn("\n\n", user_html)
        self.assertEqual(user_html.count("<div"), user_html.count("</div>"))
        self.assertNotIn("\n", user_html)

        xss_html = app_mod.build_chat_message_html({
            "role": "user",
            "content": "</div><script>alert(1)</script>",
        })
        self.assertIn("&lt;/div&gt;&lt;script&gt;", xss_html)
        self.assertNotIn("<script>", xss_html)

        # Verify DNS error renders cleanly without crashing the Streamlit app
        dns_err = core.NetworkResolutionError(
            "Could not resolve sandbox-api.drct.aero",
            details="[Errno 8] nodename nor servname provided, or not known",
        )
        with mock.patch("flight_agent.search_flights", side_effect=dns_err), \
             mock.patch("flight_agent.detect_llm_engine", return_value=cloud_fallback):
            at_err = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=15)
            at_err.run()
            at_err.chat_input[0].set_value("Baghdad to Zurich on 2027-01-15").run()
            self.assertFalse(at_err.exception, f"Error state crashed app: {at_err.exception}")
            self.assertEqual(at_err.session_state["travel_state"].last_error["category"], "dns_error")


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestGeminiIntegration(unittest.TestCase):
    def setUp(self):
        core._GEMINI_DISCOVERED_MODELS_CACHE.clear()

    def test_gemini_native_multiturn_tool_calling_preserves_thought_signature(self):
        """Verify native Gemini :generateContent auth header, schema, thoughtSignature preservation, and tool loop."""
        captured_requests = []
        sample_payload = load_sample_drct_payload()

        responses = [
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {"name": "lookup_airports", "args": {"query": "Baghdad"}},
                                "thoughtSignature": "sig_turn1_bgw",
                            },
                            {
                                "functionCall": {"name": "lookup_airports", "args": {"query": "Zurich"}},
                                "thoughtSignature": "sig_turn1_zrh",
                            },
                        ],
                    }
                }]
            },
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "search_flights",
                                    "args": {
                                        "origin_code": "BGW",
                                        "destination_code": "ZRH",
                                        "departure_date": "2027-01-15",
                                    },
                                },
                                "thoughtSignature": "sig_turn2_search",
                            }
                        ],
                    }
                }]
            },
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Found 12 live flights from BGW to ZRH on 2027-01-15. Top pick: Turkish Airlines at €545.44."}
                        ],
                    }
                }]
            },
        ]

        def fake_urlopen(req, timeout=45):
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            captured_requests.append((req.full_url, dict(req.header_items()), body))
            return _FakeHTTPResponse(responses.pop(0))

        airports = core.load_airports()
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "AIzaSyTestFakeKeyValue1234567890"}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            assistant = FlightWiseAssistant(
                airports_db=airports,
                search_fn=lambda o, d, dt: sample_payload,
                use_llm=True,
                engine_status={
                    "available": True,
                    "provider": "gemini",
                    "provider_label": "Google Gemini (Cloud)",
                    "model": "gemini-flash-latest",
                    "base_url": core.GEMINI_API_BASE_URL,
                    "reason": "",
                },
            )
            state = TravelState()
            reply = assistant.handle_message("Find flights from Baghdad to Zurich on 2027-01-15", state)

        self.assertEqual(reply.mode_used, "llm")
        self.assertTrue(reply.did_search)
        self.assertIsNone(state.last_llm_error)
        self.assertEqual(len(captured_requests), 3)

        # Verify native REST endpoint & x-goog-api-key header (never query param)
        url1, headers1, body1 = captured_requests[0]
        self.assertIn(":generateContent", url1)
        self.assertNotIn("key=", url1)
        self.assertEqual(headers1.get("X-goog-api-key"), "AIzaSyTestFakeKeyValue1234567890")
        self.assertIn("functionDeclarations", body1["tools"][0])

        # Verify step 2 preserved exact thoughtSignature parts and sent functionResponse objects
        _, _, body2 = captured_requests[1]
        model_contents = [c for c in body2["contents"] if c["role"] == "model"]
        self.assertTrue(model_contents)
        sigs = [p.get("thoughtSignature") for p in model_contents[0]["parts"]]
        self.assertEqual(sigs, ["sig_turn1_bgw", "sig_turn1_zrh"])
        func_resp_parts = [
            p for c in body2["contents"] if c["role"] == "user"
            for p in c["parts"] if "functionResponse" in p
        ]
        self.assertEqual(len(func_resp_parts), 2)

    def test_gemini_404_triggers_model_discovery_and_succeeds(self):
        """When default model returns 404, query /v1beta/models and succeed with an active Flash model."""
        called_urls = []

        def fake_urlopen(req, timeout=45):
            url = req.full_url
            called_urls.append(url)
            if url.endswith("/models"):
                return _FakeHTTPResponse({
                    "models": [
                        {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/gemini-3.6-flash", "supportedGenerationMethods": ["generateContent"]},
                    ]
                })
            if "gemini-3.6-flash:generateContent" in url:
                return _FakeHTTPResponse({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello from discovered model!"}]}}]
                })
            err_body = json.dumps({
                "error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}
            }).encode("utf-8")
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(err_body))

        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "AIzaSyTestKeyDiscovery1234567890"}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            msg = core.chat_with_gemini(
                messages=[{"role": "user", "content": "Hello"}],
                model="gemini-deprecated-model",
            )

        self.assertEqual(msg["content"], "Hello from discovered model!")
        self.assertEqual(msg["_model_used"], "gemini-3.6-flash")
        self.assertTrue(any(u.endswith("/models") for u in called_urls))

    def test_gemini_http_error_redacts_secrets_and_falls_back_cleanly(self):
        """HTTP 429/403 errors must capture status code, redact secrets, and fall back without breaking DRCT search."""
        fake_secret = "AIzaSySuperSecretKeyNeverLeak99999"
        sample_payload = load_sample_drct_payload()

        def raise_429(req, timeout=45):
            if req.full_url.endswith("/models"):
                return _FakeHTTPResponse({"models": []})
            err_body = json.dumps({
                "error": {
                    "code": 429,
                    "message": f"Quota exceeded for key {fake_secret}",
                    "status": "RESOURCE_EXHAUSTED",
                }
            }).encode("utf-8")
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(err_body))

        airports = core.load_airports()
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": fake_secret}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=raise_429):
            assistant = FlightWiseAssistant(
                airports_db=airports,
                search_fn=lambda o, d, dt: sample_payload,
                use_llm=True,
                engine_status={
                    "available": True,
                    "provider": "gemini",
                    "provider_label": "Google Gemini (Cloud)",
                    "model": "gemini-flash-latest",
                    "base_url": core.GEMINI_API_BASE_URL,
                    "reason": "",
                },
            )
            state = TravelState()
            reply = assistant.handle_message(
                "Find me an affordable flight from Baghdad to Zurich on 2027-01-15 under €1,500",
                state,
            )

        self.assertEqual(reply.mode_used, "fallback")
        self.assertEqual(len(state.ranked_offers), 12)
        self.assertIn("429", state.last_llm_error)
        self.assertIn("RESOURCE_EXHAUSTED", state.last_llm_error_detail)
        self.assertNotIn(fake_secret, state.last_llm_error)
        self.assertNotIn(fake_secret, state.last_llm_error_detail)

    def test_gemini_403_invalid_key_stops_without_retrying_other_models(self):
        """HTTP 403 invalid API key should raise immediately without retrying fallback models."""
        attempts = []

        def raise_403(req, timeout=45):
            attempts.append(req.full_url)
            err_body = json.dumps({
                "error": {"code": 403, "message": "API key not valid. Please pass a valid API key.", "status": "PERMISSION_DENIED"}
            }).encode("utf-8")
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(err_body))

        with mock.patch.dict("os.environ", {"GOOGLE_API_KEY": "AIzaSyBadKey1234567890"}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=raise_403):
            with self.assertRaises(core.LLMAPIError) as ctx:
                core.chat_with_gemini(messages=[{"role": "user", "content": "Hi"}])

        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(ctx.exception.error_status, "PERMISSION_DENIED")
        self.assertEqual(len(attempts), 1)


if __name__ == "__main__":
    unittest.main()
